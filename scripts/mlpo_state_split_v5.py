from collections import defaultdict
import hashlib
import json
import random


def balanced_state_split(keys, seed=20261017, min_size=32):
    groups = defaultdict(list)

    for index, key in enumerate(keys):
        groups[key].append(index)

    if len(groups) < 2:
        raise RuntimeError("At least two states are required")

    ordered = sorted(
        groups.items(),
        key=lambda item: (
            -len(item[1]),
            hashlib.sha256(
                repr(item[0]).encode("utf-8")
            ).hexdigest()
        )
    )

    # The dominant state is assigned to one partition.
    selection = list(ordered[0][1])
    evaluation = []

    # Assign the remaining states to the other partition.
    for _, indices in ordered[1:]:
        evaluation.extend(indices)

    if len(selection) < min_size:
        raise RuntimeError("Selection subset too small")

    if len(evaluation) < min_size:
        raise RuntimeError("Evaluation subset too small")

    selection_states = {
        keys[i] for i in selection
    }

    evaluation_states = {
        keys[i] for i in evaluation
    }

    assert selection_states.isdisjoint(evaluation_states)
    assert set(selection).isdisjoint(evaluation)
    assert len(selection) + len(evaluation) == len(keys)

    return {
        "selection": selection,
        "evaluation": evaluation,
        "selection_images": len(selection),
        "evaluation_images": len(evaluation),
        "selection_states": len(selection_states),
        "evaluation_states": len(evaluation_states),
    }
