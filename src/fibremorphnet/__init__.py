"""Desktop inference for FibreMorphNet."""

__version__ = "1.1.2"


def launch_gui() -> None:
    """Open the FibreMorphNet desktop interface."""
    from .FibreMorphNet_GUI import main

    main()
