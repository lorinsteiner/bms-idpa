import typer


def main(ctx: typer.Context) -> None:
    """
    Runs the main experiment.
    """
    from idpa.experiments import run_main

    run_main(ctx.obj)
