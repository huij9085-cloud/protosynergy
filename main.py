from __future__ import annotations

import argparse
import os

import config as cfg
from config import SEED
from ablation import run_experiment, EXPERIMENTS


def main():
    parser = argparse.ArgumentParser(
        description="Run ProtoNet / TGFE / RDTGFE / KG-align ablation experiments."
    )

    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=list(EXPERIMENTS.keys()) + ["all"],
        help="Experiment name.",
    )
    parser.add_argument(
        "--save_eval_dir",
        type=str,
        default="runs/ablation",
        help="Directory for saving results.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    parser.add_argument(
        "--n_episode",
        type=int,
        default=30,
        help="Number of few-shot test episodes per test cell.",
    )

    # -------- Gate / RDTGFE options --------
    parser.add_argument(
        "--gate_mode",
        type=str,
        default=None,
        choices=["fixed", "learnable", "dynamic", "reliability", "rdtgfe"],
        help="Gate mode. Use rdtgfe for Reliability-aware Dynamic TGFE.",
    )
    parser.add_argument(
        "--modality_dropout_p",
        type=float,
        default=None,
        help="Raw modality dropout probability for RDTGFE training, e.g., 0.10.",
    )
    parser.add_argument(
        "--reliability_loss_coeff",
        type=float,
        default=None,
        help="Penalty for assigning high weight to missing modalities, e.g., 0.05.",
    )
    parser.add_argument(
        "--reliability_logit_scale",
        type=float,
        default=None,
        help="Strength of reliability logit bias in RDTGFE.",
    )

    # -------- Cell prototype report --------
    parser.add_argument(
        "--do_cell_report",
        action="store_true",
        help="Export cell-level prototype report if cell_proto_report.py exists.",
    )
    parser.add_argument("--cell_report_topk", type=int, default=5)
    parser.add_argument(
        "--cell_repr_mode",
        type=str,
        default="concat",
        choices=["concat", "diff", "mean"],
    )
    parser.add_argument(
        "--cell_proto_dist",
        type=str,
        default="cosine",
        choices=["cosine", "l2"],
    )
    parser.add_argument("--cell_report_tsne", action="store_true")

    # -------- KG-align options --------
    parser.add_argument(
        "--kg_mechanism_path",
        type=str,
        default=None,
        help="Path to cid_mechanism_ctd.csv or cid_mechanism_ctd_improved.csv.",
    )
    parser.add_argument(
        "--kg_mechanism_type",
        type=str,
        default=None,
        choices=["gene", "pathway", "gene_pathway"],
        help="Mechanism type used by KG-align.",
    )
    parser.add_argument(
        "--kg_beta",
        type=float,
        default=None,
        help="Weight of KG-align loss. Default reads config/env KG_BETA.",
    )
    parser.add_argument(
        "--kg_align_scope",
        type=str,
        default=None,
        choices=["support_query", "query"],
        help="Apply KG-align to support+query or query samples in each episode.",
    )

    args = parser.parse_args()

    if args.gate_mode is not None:
        cfg.GATE_MODE = args.gate_mode
        os.environ["GATE_MODE"] = args.gate_mode
    if args.modality_dropout_p is not None:
        cfg.MODALITY_DROPOUT_P = float(args.modality_dropout_p)
        os.environ["MODALITY_DROPOUT_P"] = str(args.modality_dropout_p)
    if args.reliability_loss_coeff is not None:
        cfg.RELIABILITY_LOSS_COEFF = float(args.reliability_loss_coeff)
        os.environ["RELIABILITY_LOSS_COEFF"] = str(args.reliability_loss_coeff)
    if args.reliability_logit_scale is not None:
        cfg.RELIABILITY_LOGIT_SCALE = float(args.reliability_logit_scale)
        os.environ["RELIABILITY_LOGIT_SCALE"] = str(args.reliability_logit_scale)

    if args.kg_mechanism_path is not None:
        cfg.KG_MECHANISM_PATH = args.kg_mechanism_path
        os.environ["KG_MECHANISM_PATH"] = args.kg_mechanism_path
    if args.kg_mechanism_type is not None:
        cfg.KG_MECHANISM_TYPE = args.kg_mechanism_type
        os.environ["KG_MECHANISM_TYPE"] = args.kg_mechanism_type
    if args.kg_beta is not None:
        cfg.KG_BETA = float(args.kg_beta)
        os.environ["KG_BETA"] = str(args.kg_beta)
    if args.kg_align_scope is not None:
        cfg.KG_ALIGN_SCOPE = args.kg_align_scope
        os.environ["KG_ALIGN_SCOPE"] = args.kg_align_scope

    run_experiment(
        exp=args.exp,
        save_dir=args.save_eval_dir,
        seed=args.seed,
        n_episode=args.n_episode,
        do_cell_report=args.do_cell_report,
        cell_report_topk=args.cell_report_topk,
        cell_repr_mode=args.cell_repr_mode,
        cell_proto_dist=args.cell_proto_dist,
        cell_report_tsne=args.cell_report_tsne,
    )


if __name__ == "__main__":
    main()
