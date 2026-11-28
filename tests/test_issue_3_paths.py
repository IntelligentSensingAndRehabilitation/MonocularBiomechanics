import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_windows_gradio_temp_paths_resolve_to_cwd_filenames():
    from monocular_demos.paths import (
        fitted_model_filename,
        keypoints_filename,
        overlay_filename,
        video_stem,
    )

    win_path = (
        r"C:\Users\alice\AppData\Local\Temp\gradio\abcd1234\running_sagittal.mp4"
    )
    assert video_stem(win_path) == "running_sagittal"
    assert keypoints_filename(win_path) == "running_sagittal_keypoints.npz"
    assert fitted_model_filename(win_path) == "running_sagittal_fitted_model.npz"
    assert overlay_filename(win_path) == (
        r"C:\Users\alice\AppData\Local\Temp\gradio\abcd1234"
        r"\running_sagittal_overlay.mp4"
    )


def test_paths_with_dots_in_directory_and_filename():
    from monocular_demos.paths import (
        fitted_model_filename,
        keypoints_filename,
        overlay_filename,
        video_stem,
    )

    dotted_win = (
        r"C:\Users\first.last\AppData\Local\Temp\gradio\1234\trial.01.mp4"
    )
    assert video_stem(dotted_win) == "trial.01"
    assert keypoints_filename(dotted_win) == "trial.01_keypoints.npz"
    assert fitted_model_filename(dotted_win) == "trial.01_fitted_model.npz"
    assert overlay_filename(dotted_win) == (
        r"C:\Users\first.last\AppData\Local\Temp\gradio\1234\trial.01_overlay.mp4"
    )

    posix_path = "/tmp/gradio/run.1/walk.clip.mov"
    assert video_stem(posix_path) == "walk.clip"
    assert keypoints_filename(posix_path) == "walk.clip_keypoints.npz"
    assert fitted_model_filename(posix_path) == "walk.clip_fitted_model.npz"
    assert overlay_filename(posix_path) == "/tmp/gradio/run.1/walk.clip_overlay.mp4"


def test_main_uses_cross_platform_path_helpers():
    source = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
    assert '.split("/")[-1]' not in source
    assert "keypoints_filename" in source
    assert "fitted_model_filename" in source

    tree = ast.parse(source)
    funcs = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    # save_metrabs_data should write the npz once after the frame loop.
    save_fn = funcs["save_metrabs_data"]
    for_loops = [n for n in save_fn.body if isinstance(n, ast.For)]
    assert len(for_loops) == 1
    assert not any(isinstance(n, ast.With) for n in ast.walk(for_loops[0]))
    assert any(isinstance(n, ast.With) for n in save_fn.body)

    # Early-return tuple lengths must match normal returns for Gradio outputs.
    for fn_name in ("render_mjx", "load_and_visualize_data"):
        fn = funcs[fn_name]
        return_lengths = {
            len(n.value.elts)
            for n in ast.walk(fn)
            if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)
        }
        assert return_lengths == {2}, (
            f"{fn_name} returned inconsistent tuple lengths: {return_lengths}"
        )


def test_visualize_uses_overlay_filename():
    vis_path = REPO_ROOT / "monocular_demos" / "biomechanics_mjx" / "visualize.py"
    source = vis_path.read_text(encoding="utf-8")
    assert "video_path.split('.')[0]" not in source
    assert "overlay_filename" in source
