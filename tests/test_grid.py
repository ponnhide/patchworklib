def test_grid_version_check():
    import warnings
    from pathlib import Path
    from runpy import run_path

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="distutils Version classes are deprecated",
            category=DeprecationWarning,
        )
        run_path(str(Path(__file__).resolve().parents[1] / "patchworklib" / "modified_grid.py"))
