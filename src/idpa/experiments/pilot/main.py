from idpa.experiments.shared.random import enable_determinism


def run() -> None:
    enable_determinism()
    print("Pilot experiment!")
