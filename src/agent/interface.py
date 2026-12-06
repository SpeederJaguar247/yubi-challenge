"""The only surface the tournament adapter and the simulator talk to."""
from __future__ import annotations

from typing import Protocol, Sequence

from src.engine.types import Action, Fill, Print, Snapshot


class Agent(Protocol):
    owner_id: int

    def on_tick(
        self,
        snap: Snapshot,
        own_fills: Sequence[Fill],
        public_prints: Sequence[Print],
    ) -> Sequence[Action]:
        """Called once per tick (SPEC §11 step 4). Actions arrive next tick."""
        ...
