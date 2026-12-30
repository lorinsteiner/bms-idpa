import subprocess

from idpa.experiments.shared.paths import PROJECT_ROOT


def get_git_commit_hash() -> str:
    """Return the project's Git commit hash or "unknown" if Git cannot resolve HEAD."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError, FileNotFoundError:
        return "unknown"
