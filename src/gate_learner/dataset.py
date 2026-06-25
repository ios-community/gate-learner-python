"""Dataset generator for N-input logic gates (OR and XOR)."""

from gate_learner.error import InvalidArchitectureError


def generate_or(inputs: int) -> list[tuple[list[float], list[float]]]:
    """Generate the truth table for an N-input OR gate.

    Args:
        inputs: Number of inputs.

    Returns:
        A list of tuples containing input and target lists.

    Raises:
        InvalidArchitectureError: If inputs >= 20.

    Examples:
        >>> dataset = generate_or(2)
        >>> len(dataset)
        4
    """
    if inputs >= 20:
        raise InvalidArchitectureError(f"N-input value ({inputs}) is too large, max supported is 19.")

    num_samples = 1 << inputs
    dataset = []
    for i in range(num_samples):
        input_vec = []
        any_one = False
        for bit in range(inputs):
            if (i >> bit) & 1 == 1:
                any_one = True
                input_vec.append(1.0)
            else:
                input_vec.append(0.0)
        target = [1.0 if any_one else 0.0]
        dataset.append((input_vec, target))
    return dataset


def generate_xor(inputs: int) -> list[tuple[list[float], list[float]]]:
    """Generate the truth table for an N-input XOR gate (parity problem).

    Args:
        inputs: Number of inputs.

    Returns:
        A list of tuples containing input and target lists.

    Raises:
        InvalidArchitectureError: If inputs >= 20.

    Examples:
        >>> dataset = generate_xor(2)
        >>> len(dataset)
        4
    """
    if inputs >= 20:
        raise InvalidArchitectureError(f"N-input value ({inputs}) is too large, max supported is 19.")

    num_samples = 1 << inputs
    dataset = []
    for i in range(num_samples):
        input_vec = []
        ones_count = 0
        for bit in range(inputs):
            if (i >> bit) & 1 == 1:
                ones_count += 1
                input_vec.append(1.0)
            else:
                input_vec.append(0.0)
        target = [1.0 if ones_count % 2 == 1 else 0.0]
        dataset.append((input_vec, target))
    return dataset
