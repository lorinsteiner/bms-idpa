import typer


def pilot(ctx: typer.Context) -> None:
    """
    Runs the pilot experiment.
    """
    from idpa.experiments import run_pilot

    run_pilot(ctx.obj)
