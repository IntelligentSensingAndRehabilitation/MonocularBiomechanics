import ntpath
import posixpath
from pathlib import PurePosixPath


def video_stem(video_path: str) -> str:
    """Return the base filename stem for a POSIX or Windows video path."""
    return PurePosixPath(video_path.replace("\\", "/")).stem


def keypoints_filename(video_path: str) -> str:
    """Return the working-directory keypoints filename for a video path."""
    return f"{video_stem(video_path)}_keypoints.npz"


def fitted_model_filename(video_path: str) -> str:
    """Return the working-directory fitted model filename for a video path."""
    return f"{video_stem(video_path)}_fitted_model.npz"


def overlay_filename(video_path: str) -> str:
    """Return the overlay output path alongside a POSIX or Windows video path."""
    is_windows = "\\" in video_path or bool(ntpath.splitdrive(video_path)[0])
    path_mod = ntpath if is_windows else posixpath
    root, _ = path_mod.splitext(video_path)
    return f"{root}_overlay.mp4"
