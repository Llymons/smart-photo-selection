"""Command-line interface for the smart photo selector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .image_ops import list_images
from .pipeline import SelectionConfig, SmartPhotoSelector, save_results
from .ranking import PairwiseRanker
from .scoring import ScoringWeights


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sps",
        description="智能选片：从同一场景的一组照片中选出最佳照片与取景框",
    )
    parser.add_argument("--version", action="version", version=f"sps {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="生成合成演示序列并运行选片")
    demo.add_argument("--out", default="outputs/demo", help="输出目录")
    demo.add_argument("--series-dir", default="examples/demo_series",
                      help="演示图片输出目录")

    select = sub.add_parser("select", help="对目录中的一组照片进行选片")
    select.add_argument("--input", required=True, help="同一场景的照片目录")
    select.add_argument("--out", default="outputs/run", help="输出目录")
    select.add_argument("--ranker", default=None, help="训练好的 PairwiseRanker JSON")
    select.add_argument("--context", default="", help="场景描述（用于 VLM 评审）")
    select.add_argument("--weights", default="0.30,0.20,0.30,0.20",
                        help="technical,aesthetic,composition,semantic 权重")
    select.add_argument("--max-candidates", type=int, default=80,
                        help="每张照片最多保留的候选框数量")

    final_train = sub.add_parser(
        "final-train",
        help="期末真实任务：在带 GT 的组照上交叉验证并训练偏好排序器",
    )
    final_train.add_argument("--data", default="../testA",
                             help="带 GT.jpg 的标注数据根目录")
    final_train.add_argument("--out-dir", default="outputs/final",
                             help="模型与实验报告输出目录")
    final_train.add_argument("--l2", type=float, default=0.001,
                             help="L2 正则系数（默认由分组交叉验证选定）")
    final_train.add_argument("--splits", type=int, default=5,
                             help="重复分组交叉验证折数")
    final_train.add_argument("--repeats", type=int, default=20,
                             help="重复分组交叉验证次数；0 表示跳过")
    final_train.add_argument("--seed", type=int, default=20261220,
                             help="重复分组划分的随机种子")
    final_train.add_argument("--skip-loo", action="store_true",
                             help="跳过留一组交叉验证以加快调试")

    final_predict = sub.add_parser(
        "final-predict",
        help="期末真实任务：用训练好的偏好排序器生成盲测完整排序",
    )
    final_predict.add_argument("--data", default="../testB",
                               help="无 GT 的测试数据根目录")
    final_predict.add_argument("--model", default="outputs/final/model.json",
                               help="final-train 保存的模型 JSON")
    final_predict.add_argument("--out", default="outputs/final/submission.csv",
                               help="待提交的 folder,ranking CSV")
    final_predict.add_argument("--details", default=None,
                               help="逐图得分与特征贡献 JSON（默认与 CSV 同目录）")
    final_predict.add_argument(
        "--preset", default="balanced", choices=["balanced", "detail_focus", "composition_focus", "vivid_color"],
        help="可控选片起点：balanced 保持训练默认；其余预设强调不同审美线索",
    )
    final_predict.add_argument(
        "--control", action="append", default=[], metavar="NAME=FACTOR",
        help="覆盖线索权重，例如 detail=2、composition=1.5、color=-1、tone=0；可重复",
    )
    final_predict.add_argument(
        "--insights", default=None,
        help="首选/次选决策卡与翻转阈值 JSON（默认输出到 CSV 同目录的 selection_insights.json）",
    )

    sub.add_parser(
        "final-controls",
        help="查看可控选片的四类线索、取值含义和内置偏好预设",
    )

    final_stability = sub.add_parser(
        "final-stability",
        help="期末稳健性分析：留一训练场景重训，统计盲测首选的 jackknife 共识",
    )
    final_stability.add_argument("--train", default="../testA",
                                 help="带 GT 的训练场景根目录")
    final_stability.add_argument("--data", default="../testB",
                                 help="待分析的盲测场景根目录")
    final_stability.add_argument("--model", default="outputs/final/model.json",
                                 help="冻结的默认模型 JSON")
    final_stability.add_argument("--out", default="outputs/final/stability.json",
                                 help="稳定性报告 JSON")
    final_stability.add_argument("--insights", default="outputs/final/selection_insights.json",
                                 help="用于合并复核队列的决策卡 JSON；不存在则跳过")
    final_stability.add_argument("--review-out", default="outputs/final/review_queue.json",
                                 help="结合小分差与低共识的人工复核队列 JSON")
    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo import main as demo_main
    demo_main(out_dir=args.out, series_dir=args.series_dir)
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    input_dir = Path(args.input)
    paths = list_images(input_dir)
    if not paths:
        print(f"未在 {input_dir} 中找到图片", file=sys.stderr)
        return 2

    weights = ScoringWeights(*[float(v) for v in args.weights.split(",")])
    config = SelectionConfig(weights=weights, context=args.context)
    config.candidate.max_candidates = args.max_candidates
    ranker = PairwiseRanker.load(args.ranker) if args.ranker else None

    selector = SmartPhotoSelector(config=config, ranker=ranker)
    series = selector.select_series(paths)
    outputs = save_results(series, args.out)

    print(f"最佳照片：{series.selected.path.name}")
    print(f"最佳取景框：{series.selected.best.crop.box}")
    for photo in series.ranking:
        print(f"  #{photo.rank} {photo.path.name:<32} "
              f"total={photo.best.score.total:.4f} series={photo.series_score:.4f}")
    print(json.dumps({k: str(v) for k, v in outputs.items()},
                     ensure_ascii=False, indent=2))
    return 0


def _cmd_final_train(args: argparse.Namespace) -> int:
    from .final_data import load_labelled_groups
    from .final_pipeline import (
        build_training_report,
        extract_labelled_features,
        train_final_model,
    )

    groups = load_labelled_groups(args.data)
    print(f"读取标注组 {len(groups)} 组，正在提取候选级特征……", flush=True)
    features = extract_labelled_features(groups)
    print(
        f"共 {len(features.groups)} 张 GT 正样本、{features.pairs} 张其他候选，"
        f"{len(features.feature_names)} 维特征",
        flush=True,
    )
    model = train_final_model(features, l2=args.l2)
    report = build_training_report(
        features, model,
        n_splits=args.splits, n_repeats=args.repeats, seed=args.seed,
        include_loo=not args.skip_loo,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.json"
    metrics_path = out_dir / "metrics.json"
    model.save(model_path)
    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"最终模型：{model_path}")
    print(f"训练与评测报告：{metrics_path}")
    if "leave_one_group_out" in report:
        summary = report["leave_one_group_out"]["summary"]
        print(
            "留一组交叉验证："
            f"Top-1 {summary['top1_correct']}/{summary['groups']}="
            f"{summary['top1_accuracy']:.1%}，"
            f"成对准确率 {summary['pairwise_accuracy']:.1%}，"
            f"MRR {summary['mrr']:.3f}"
        )
    if "repeated_group_cv" in report:
        summary = report["repeated_group_cv"]["summary"]
        print(
            f"重复 {args.splits} 折分组交叉验证（{args.repeats} 次）："
            f"Top-1 {summary['top1_accuracy_mean']:.1%}"
            f"±{summary['top1_accuracy_std']:.1%}，"
            f"成对准确率 {summary['pairwise_accuracy_mean']:.1%}，"
            f"MRR {summary['mrr_mean']:.3f}"
        )
    return 0


def _cmd_final_predict(args: argparse.Namespace) -> int:
    from .selection_insights import build_selection_insights
    from .final_data import load_blind_groups
    from .final_pipeline import write_submission_csv
    from .preference_controls import parse_control_overrides, SelectionControls
    from .preference_ranker import PairwiseLogisticRanker

    groups = load_blind_groups(args.data)
    model = PairwiseLogisticRanker.load(args.model)
    try:
        overrides = parse_control_overrides(args.control)
        controls = SelectionControls.from_preset(args.preset, overrides or None)
    except (KeyError, ValueError) as exc:
        print(f"可控选片参数无效：{exc}", file=sys.stderr)
        return 2
    detailed, elapsed = write_submission_csv(
        model, groups, args.out, controls=controls,
    )
    details_path = (Path(args.details) if args.details
                    else Path(args.out).parent / "ranking_details.json")
    details_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "submission": str(args.out),
        "groups": len(groups),
        "candidates": sum(len(g.candidates) for g in groups),
        "elapsed_seconds": elapsed,
        "model": {
            "type": model.model_type,
            "feature_count": len(model.feature_names),
            "l2": model.l2,
        },
        "controls": controls.as_dict(),
        "predictions": detailed,
    }
    details_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    insights = build_selection_insights(detailed, controls=controls)
    insights_path = (Path(args.insights) if args.insights
                     else Path(args.out).parent / "selection_insights.json")
    insights_path.parent.mkdir(parents=True, exist_ok=True)
    insights_path.write_text(
        json.dumps(insights, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"已完成 {len(groups)} 组、{payload['candidates']} 张候选的排序，"
          f"特征与排序耗时 {elapsed:.2f} 秒")
    print(f"提交文件：{args.out}（已校验组数、编号完整性与唯一性）")
    print(f"逐图得分与贡献：{details_path}")
    print(f"决策卡与翻转阈值：{insights_path}")
    print("可控选片设置：" + "，".join(
        f"{name}={controls.emphasis[name]:g}" for name in controls.emphasis
    ))
    for group in groups:
        top = detailed[group.name][0]
        card = insights["groups"][group.name]
        flag = "  [分差小，建议复核]" if card["review_by_margin"] else ""
        print(f"  {group.name}: {top['id']}  (score={top['score']:.3f}){flag}")
    return 0


def _cmd_final_controls(args: argparse.Namespace) -> int:
    from .preference_controls import (
        CONTROL_DESCRIPTIONS,
        CONTROL_LABELS,
        CONTROL_ORDER,
        MAX_EMPHASIS,
        MIN_EMPHASIS,
        PRESETS,
        SelectionControls,
    )

    print("可控选片：不重训模型，只调四类线索的重视程度")
    print(f"系数范围 [{MIN_EMPHASIS:g}, {MAX_EMPHASIS:g}]；"
          "1=训练默认，0=忽略该线索，>1=加强，负值=反转该线索的已学方向。")
    print("\n四类控制：")
    for name in CONTROL_ORDER:
        print(f"  {name:<12} {CONTROL_LABELS[name]}：{CONTROL_DESCRIPTIONS[name]}")
    print("\n内置预设：")
    for key, preset in PRESETS.items():
        controls = SelectionControls.from_preset(key)
        changed = {k: v for k, v in controls.emphasis.items() if v != 1.0}
        suffix = "全为 1" if not changed else "，".join(f"{k}={v:g}" for k, v in changed.items())
        print(f"  {key:<18} {preset.label}（{suffix}）")
        print(f"  {'':<18} {preset.description}")
    print("\n自定义示例：--preset balanced --control detail=2 --control color=-1 --control tone=0")
    return 0


def _cmd_final_stability(args: argparse.Namespace) -> int:
    from .final_data import load_blind_groups, load_labelled_groups
    from .final_pipeline import extract_labelled_features
    from .preference_ranker import PairwiseLogisticRanker
    from .selection_insights import build_review_queue
    from .stability import jackknife_stability

    print("读取训练场景、盲测候选与冻结模型……", flush=True)
    training = extract_labelled_features(load_labelled_groups(args.train))
    blind = load_blind_groups(args.data)
    model = PairwiseLogisticRanker.load(args.model)
    print(
        f"逐一留出 {len(training.groups)} 个训练场景并重训，"
        "再对每组盲测候选做首选投票……",
        flush=True,
    )
    report = jackknife_stability(training, blind, model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = report["summary"]
    print(
        f"稳健性报告：{out}\n"
        f"高共识(≥90%) {summary['high']} 组，中共识(≥75%) {summary['medium']} 组，"
        f"低共识 {summary['low']} 组；完全一致 {summary['unanimous']}/{len(blind)} 组"
    )
    for group in blind:
        item = report["groups"][group.name]
        print(
            f"  {group.name}: 默认首选 {item['base_top']}，"
            f"重训支持 {item['base_top_support']}/{item['refits']}"
            f"={item['base_top_frequency']:.0%} [{item['stability_level']}]"
        )
    insights_path = Path(args.insights)
    if insights_path.is_file():
        insights = json.loads(insights_path.read_text(encoding="utf-8"))
        queue = build_review_queue(insights, report)
        review_path = Path(args.review_out)
        review_path.parent.mkdir(parents=True, exist_ok=True)
        review_path.write_text(
            json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        names = "、".join(item["folder"] for item in queue["queue"])
        print(
            f"人工复核队列：{review_path}\n"
            f"建议优先查看 {queue['summary']['review_groups']}/{queue['summary']['total_groups']} 组"
            f"（分差小或重训共识未达高）：{names or '无'}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "select":
        return _cmd_select(args)
    if args.command == "final-train":
        return _cmd_final_train(args)
    if args.command == "final-predict":
        return _cmd_final_predict(args)
    if args.command == "final-controls":
        return _cmd_final_controls(args)
    if args.command == "final-stability":
        return _cmd_final_stability(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
