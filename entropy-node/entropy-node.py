import numpy as np

def entropy_node(y):
    """
    Compute entropy for a single node using stable logarithms.
    """

    values, counts = np.unique(y, return_counts=True)
    
    probs = counts / counts.sum()
    
    probs = probs[probs > 0]
    
    entropy = -np.sum(probs * np.log2(probs))
    
    return entropy