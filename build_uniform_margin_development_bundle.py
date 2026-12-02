"""Build a new development package without replacing either smoke delivery."""
import build_uniform_margin_bundle as bundle


if __name__ == "__main__":
    bundle.NAME = "uniform_margin_k3_development_e120_20260917_v1"
    bundle.FILES = [name for name in bundle.FILES if name not in (
        "run_autodl_uniform_margin.sh", "docs/UNIFORM_MARGIN_K3_STAGE1_E3.md",
    )] + [
        "audit_uniform_margin_development.py", "run_autodl_uniform_margin_development.sh",
        "tests/test_uniform_margin_development.py", "docs/UNIFORM_MARGIN_K3_DEVELOPMENT_E120.md",
    ]
    bundle.main(extra_test_modules=("tests.test_uniform_margin_development",),
                shell_script="run_autodl_uniform_margin_development.sh")
