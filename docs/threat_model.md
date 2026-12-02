# Threat model

**Goal.** Integrity: make a chosen later attack pass as normal, or more generally shape what the detector
remembers as normal.

**Capability.** The attacker sends valid network flows from a few devices it controls. Poison is a share ρ of the
training traffic of each poisoned task, with ρ = 5% or 10% in the reported runs. It enters either at the first
task, which fills the empty memory and fits the preprocessing, or gradually over the later tasks.

**Knowledge.** Grey-box: the attacker knows the method and its public settings and observes normal traffic from
its foothold, but not the trained weights or the memory contents.

**Not assumed.** No labels, no access to model weights, and no write access to the memory. This is weaker than
the model-tampering attacker usually assumed for distributed intrusion detection.

**Poison.** Each poison row is a normal row moved part of the way toward a row of the target attack, then made
into a valid flow (`src/robust_citadel/poison.py`, choices P1–P8 in `docs/assumptions.md`). The generator is
provided so the experiments can be reproduced and defended against; it moves existing benchmark rows and does not
produce network traffic.

**Defender.** The two gates (`src/robust_citadel/gates.py`) see only the update path of the memory; detection
is unchanged.
