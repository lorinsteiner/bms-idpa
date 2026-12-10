import typer


def test(ctx: typer.Context) -> None:
    """
    Run the pytest test suite.
    Any extra arguments are forwarded directly to pytest.
    This subcommand is not visible outside dev mode.
    """
    import pytest

    raise typer.Exit(code=pytest.main(list(ctx.args)))
