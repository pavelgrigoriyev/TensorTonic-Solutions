import numpy as np

def dropout(x, p=0.5, seed=None):
    """
    Apply dropout to input x with probability p.
    
    Returns:
        output: x with dropped units zeroed and others scaled by 1/(1-p)
        dropout_pattern: same shape as x, 1 for kept units, 0 for dropped units
    """
    x = np.array(x, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # mask: 1 = keep, 0 = drop
    mask = (rng.random(x.shape) >= p).astype(np.float64)

    # scale mask to preserve expected value
    mask_scaled = mask / (1 - p) if p < 1 else mask  # avoid div by zero when p=1

    output = x * mask_scaled

    return output, mask_scaled