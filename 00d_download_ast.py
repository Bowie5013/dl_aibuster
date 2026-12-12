"""
Download the pretrained AST weights ONCE, on a machine with internet (wICE: a LOGIN node),
into paths.weights_ast. Compute nodes then load them from disk (no internet there).

    python 00d_download_ast.py                      # uses $AIMUSIC_CONFIG / config/local.toml
    python 00d_download_ast.py --config config/wice.toml

Model: MIT/ast-finetuned-audioset-10-10-0.4593 (Gong et al., 2021), ~350 MB.
"""

from __future__ import annotations

from common import Paths, base_argparser, load_config

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"


def main():
    args = base_argparser(__doc__).parse_args()
    cfg = load_config(args.config)
    out = Paths(cfg).weights_ast
    if (out / "config.json").exists():
        print(f"already there: {out}")
        return
    from transformers import ASTForAudioClassification
    model = ASTForAudioClassification.from_pretrained(MODEL_ID)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    print(f"saved {MODEL_ID} to {out}")


if __name__ == "__main__":
    main()
