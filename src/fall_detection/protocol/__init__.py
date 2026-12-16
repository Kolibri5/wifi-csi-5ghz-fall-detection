"""Versioned collection protocols and deterministic trial expansion.

This package depends on nothing else in ``fall_detection``; ``recording``,
``analysis`` and the apps import from it. Import from the defining module:
``protocol.model`` holds the protocol, scenario, trial and timing types and
``ProtocolError``; ``protocol.loader`` holds ``load_protocol``,
``protocol_from_mapping`` and ``select_blocks``. Editing a session's queue while
it records belongs to ``recording.plan``.
"""
