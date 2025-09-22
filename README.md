# Project : Symbolic Regression with Genetic Programming Project


**Objective:**

The objective of this project is to implement a Genetic Programming (GP) algorithm to solve the problem of symbolic regression. Symbolic regression involves finding mathematical expressions that best approximate a target function, given a set of input-output data points.
 Rather than assuming a predetermined model structure, I allow the GP algorithm to simultaneously discover both the form and parameters of candidate functions, guided solely by their fitness on training data.

**Overview:**

Symbolic regression searches the space of mathematical expressions to discover both the form and parameters of the model. This project uses the `gxgp` library to evolve expression trees capable of approximating the hidden generating function behind a dataset.

To ensure numerical stability and robustness during evolution, i implemented a variety of custom mathematical primitives (e.g., protected division, logarithm, power, square root) that safely handle edge cases such as division by zero and overflow.

The resulting models are evaluated using the Mean Squared Error (MSE) between predicted and actual outputs, with the goal of minimizing this metric through genetic evolution.






## Introduction

I implemented a suite of “protected” primitives—including safe division, logarithm, power, square root, and trigonometric operations—to prevent runtime errors and ensure numerical stability during evolution. By wrapping traditional operators with guards against invalid inputs (e.g., division by zero or negative logarithms), I can widen the search space without sacrificing robustness and avoiding errors that can slow computations down.

Building on the `gxgp` library, I represent individuals as expression trees (via `DagGP`) and apply standard genetic operators: subtree crossover, point mutation, and tournament selection. I incorporate elitism to preserve top solutions and tune mutation and crossover probabilities to balance exploration versus exploitation.

 I measure fitness mainly by using Mean Squared Error (MSE) between predicted and actual values and track convergence over generations. I use tree lenght as a small penalty to avoid overexpansions of the tree when the generations are still few, relaxing the penalty later in the evolution.





# Custom Mathematical Primitives

This section provides a brief description of each custom mathematical function implemented in the code, along with its purpose and any special handling.

The reason i implemented so many is because in problem 2 i could not reach a good fitness value, so went wild with the operators thinking it was some weird operator the missing link (it was not)

---

## Trigonometric Functions

### `custom_sin(x)`  
Sine function that wraps `np.sin`, allowing it to accept both scalars and NumPy arrays.

### `custom_cos(x)`  
Cosine function that wraps `np.cos`, allowing it to accept both scalars and NumPy arrays.

### `custom_tanh(x)`  
Hyperbolic tangent function that wraps `np.tanh`, allowing it to accept both scalars and NumPy arrays.

### `sin1_over_x(x)`  
Computes `sin(1/x)` with a small epsilon (`1e-6`) added to `x` to prevent division by zero.

### `sinc(x)`  
Normalized sinc function, implemented as `np.sinc(x/π)`, which gracefully handles `x = 0`.

---

## Exponential & Logarithmic

### `custom_exp(x)`  
Clips `x` to the range [-100, 100] before calling `np.exp`, preventing overflow.

### `safe_exp(x)`  
Identical to `custom_exp`, but named to emphasize “overflow-safe” behavior.

### `safe_log(x)`  
Protected logarithm: computes `np.log(abs(x) + 1e-6)`, avoiding `log(0)` or negative inputs.

---

## Power & Root

### `square(x)`  
Returns \(x^2\).

### `cube(x)`  
Returns \(x^3\).

### `safe_pow(x, y)`  
1. Takes absolute value of `x` and replaces values below `1e-6` with `1e-6`.  
2. Clips the base to [0, 100] to avoid overflow.  
3. Raises the processed base to the power `y`.

### `safe_sqrt(x)`  
Computes \(\sqrt{|x|}\), ensuring the argument to `np.sqrt` is non-negative.

---

## Division & Modulo

### `safe_div(x, y)`  
Performs \(x / (y + 1e-6)\), adding a small epsilon to the denominator to avoid division by zero.

### `reciprocal(x)`  
Returns \(1 / (x + 1e-6)\), protecting against division by zero.

### `mod(x, y)`  
Computes `np.mod(x, y + 1e-6)`, preventing modulo by zero.

---

## Activation‐Style Functions

### `sigmoid(x)`  
Logistic sigmoid: \(1 / (1 + \exp(-x))\).

### `softsign(x)`  
Softsign: \(x / (1 + |x|)\).

### `hard_sigmoid(x)`  
Clipped linear approximation of sigmoid: \(\mathrm{clip}((x + 1)/2,\,0,\,1)\).

### `logit(x)`  
Inverse sigmoid with clipping:  
1. Clips `x` to [1e-6, 1−1e-6]  
2. Computes \(\log(x / (1 - x))\).

### `relu(x)`  
Rectified Linear Unit: `np.maximum(0, x)`.

### `leaky_relu(x, α=0.01)`  
Leaky ReLU: `x` if `x > 0`, otherwise `α * x`.

### `elu(x, α=1.0)`  
Exponential Linear Unit: `x` if `x > 0`, otherwise `α*(exp(x) − 1)`.

### `swish(x)`  
Swish activation: `x * sigmoid(x)`.

### `mish(x)`  
Mish activation: `x * tanh(ln(1 + exp(x)))`.

### `bent_identity(x)`  
Bent Identity: \(\tfrac{\sqrt{x^2 + 1} - 1}{2} + x\).

---

## Waveform Functions

### `sawtooth(x)`  
Standard sawtooth wave:  
\[
2\!\bigl(\tfrac{x}{2\pi} - \lfloor 0.5 + \tfrac{x}{2\pi}\rfloor\bigr)
\]

### `triangle_wave(x)`  
Triangle wave:  
\[
2\,\bigl|2(\tfrac{x}{2\pi} - \lfloor \tfrac{x}{2\pi} + 0.5\rfloor)\bigr| - 1
\]

### `square_wave(x)`  
Square wave, implemented as `np.sign(np.sin(x))`.

---

## Pairwise Operators

### `max_op(x, y)`  
Element-wise maximum of `x` and `y`.

### `min_op(x, y)`  
Element-wise minimum of `x` and `y`.

### `average(x, y)`  
Element-wise average: \((x + y)/2\).

---

**Notes:**

- All functions accept NumPy arrays (and scalars) as inputs and return arrays of the same shape.  
- Small epsilons (`1e-6`) and clipping (`np.clip`) are used consistently to prevent numerical issues such as division by zero, overflow, and invalid arguments for logarithms and square roots.  
- Activation-style functions broaden the search space of symbolic regression by providing both linear and non-linear transformation primitives.  






# Data Loading and Preprocessing

This section of code selects a problem dataset, loads the input–output arrays, and applies subsampling if the number of samples exceeds a maximum threshold. Finally, it reshapes the inputs so that each row corresponds to one sample.

---






## Load Problem Data

This section selects the problem dataset, loads the raw inputs and targets, applies subsampling if the number of samples exceeds a threshold, and reshapes the input matrix.

```python
# -------------------------------
# Load problem data
# -------------------------------
selected_problem = 8
data = np.load(f'../data/problem_{selected_problem}.npz')
x_data = data['x']
y_data = data['y']

MAX_SAMPLES = 1000000000
if y_data.shape[0] > MAX_SAMPLES:
    step = y_data.shape[0] // MAX_SAMPLES
    y_true = y_data[::step][:MAX_SAMPLES]
    x_data = x_data[:, ::step][:, :MAX_SAMPLES]
else:
    y_true = y_data

# Transpose x_data so that each row is one sample and each column is one variable.
x_data = x_data.T  



```

I used MAX_SAMPLES to limit the number of samples when testing new algorithms around 2000, and increased it to 5000 when running the whole program to avoid excessive computational times.
For the september exam i ran it with a higher number (1000000000) to avoid not reaching the optimal solution due just to a lack of data points.



---



```python
# -------------------------------
# Set up operators and GP parameters
# -------------------------------
# Use one consistent set of operators
operators = [
    operator.add,       # binary: +
    operator.sub,       # binary: -
    operator.mul,       # binary: *
    safe_div,           # binary: protected division
    square,             # unary: square
    cube,               # unary: cube
    custom_sin,         # unary: sine
    custom_cos,         # unary: cosine
    custom_exp,         # unary: exponential (with clipping)
    safe_log,           # unary: protected logarithm
    safe_sqrt,          # unary: protected square root
    custom_tanh,        # unary: tanh
    safe_pow,           # binary: protected power
    reciprocal,         # unary: reciprocal
    sigmoid,            # unary: sigmoid
    gaussian,           # unary: gaussian
    relu,               # unary: ReLU
    leaky_relu,         # unary: leaky ReLU
    elu,                # unary: ELU
    swish,              # unary: swish
    mish,               # unary: mish
    sin1_over_x,        # unary: sin(1/x)
    sinc,               # unary: sinc
    sawtooth,           # unary: sawtooth wave
    triangle_wave,      # unary: triangle wave
    square_wave,        # unary: square wave
    bent_identity,      # unary: bent identity
    softsign,           # unary: softsign
    hard_sigmoid,       # unary: hard sigmoid
    logit,              # unary: logit
    mod,                # binary: modulo
    max_op,             # binary: max
    min_op,             # binary: min
    average             # binary: average
]

# Adjusted parameter settings to allow for more growth and complexity
POP_SIZE = 4000          
NUM_GENS = 500         
OFFSPRING_NUM = 1200      
INITIAL_SIZE_MIN = 1    # Minimum size for initial trees
INITIAL_SIZE_MAX = 15   # Maximum size for initial trees 
TOURN_SIZE = 9        
LENGTH_PENALTY = 0
CROSSOVER_PROB = 0.7    
MUTATION_PROB = 0.3     
MAX_TREE_DEPTH = 15     
ADAPTIVE_PENALTY = True 
MIN_SEMANTIC_THRESHOLD = 0.01  

# -------------------------------
# Initialize the GP system with consistent operators
# -------------------------------
gp = DagGP(
    operators=operators,
    variables=x_data.shape[1],
    constants=np.linspace(-5, 5, 2000)
)


```


This is where i set the parameters for the code


---


```python
# -------------------------------
# Tree Structure Functions
# -------------------------------

# -------------------------------
# Tree Structure Functions
# -------------------------------
def get_operator_arity(op):
    """Determine the arity of an operator based on its function signature."""
    import inspect
    
    # Handle built-in operators
    if op in [operator.add, operator.sub, operator.mul]:
        return 2
    
    # For custom functions, check the number of parameters
    try:
        sig = inspect.signature(op)
        params = [p for p in sig.parameters.values() 
                 if p.default == p.empty and p.name not in ['alpha']]  # Exclude optional params
        return len(params)
    except:
        # If inspection fails, assume unary
        return 1

# Create dictionaries for quick lookup
unary_operators = [
    square, cube, custom_sin, custom_cos, custom_exp, safe_log, safe_sqrt,
    """custom_tanh, reciprocal, sigmoid, gaussian, relu, leaky_relu, elu,
    swish, mish, sin1_over_x, sinc, sawtooth, triangle_wave, square_wave,
    bent_identity, softsign, hard_sigmoid, logit"""
]

binary_operators = [
    operator.add, operator.sub, operator.mul, safe_div, safe_pow,
    """mod, max_op, min_op, average"""
]


#used done
def collect_nodes(node, nodes_list=None):
    """Collect all nodes in a tree into a list."""
    if nodes_list is None:
        nodes_list = []
    nodes_list.append(node)
    # Use public API for successors.
    for child in node.successors:
        collect_nodes(child, nodes_list)
    return nodes_list

#used done
def get_tree_depth(node, depth=0, max_depth=0):
    """Calculate the maximum depth of a tree."""
    current_depth = depth + 1
    max_depth = max(max_depth, current_depth)
    # Use public API for successors.
    for child in node.successors:
        max_depth = get_tree_depth(child, current_depth, max_depth)
    return max_depth

```


## Tree Structure Functions

- **`get_operator_arity(op)`**  
  Determine the number of operands `op` expects (used when building/mutating trees).  
  - Returns an integer arity used to choose/validate operator replacements.  
  - Prefers explicit checks for common binary ops, falls back to callable signature inspection, and returns `1` if unknown.  
  - Used by the tree constructor and mutation operators to enforce arity constraints.

- **`unary_operators` / `binary_operators`**  
  Lookup lists of available operators used during initialization and mutation.  
  - Contain actual callable objects (with placeholder names as strings for pending additions).  
  - Used for sampling operators, validating node replacements, and reporting available primitives.

- **`collect_nodes(node, nodes_list=None)`**  
  Gather every node from the subtree rooted at `node` into a flat Python list.  
  - Performs a depth-first, pre-order traversal and returns the accumulator list.  
  - Used to pick random mutation targets, compute tree statistics, and serialize trees.  
  - Note: recursive; very deep trees may hit the recursion limit (iterative alternative can be used if needed).

- **`get_tree_depth(node, depth=0, max_depth=0)`**  
  Compute the maximum depth (height) of the tree rooted at `node` (root counted as depth 1).  
  - Recursively tracks the current depth and propagates the maximum across successors.  
  - Used to enforce maximum-depth constraints and for diagnostics/performance checks.  
  - Note: recursion-based; consider an iterative BFS/stack approach for extremely deep trees.

---



---




```python
# -------------------------------
# Define an improved fitness evaluation function with adaptive complexity penalty
# -------------------------------
def unified_compute_fitness(ind, generation=0, pop_stats=None):
    
    try:
        pred = gp.evaluate2(ind, x_data, variable_names=[f'x{i}' for i in range(x_data.shape[1])])
        pred = np.array(pred)

        if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
            return -1e30

        mse_val = np.mean((pred - y_true) ** 2)
        complexity = len(collect_nodes(ind))
        
        # Base fitness is negative MSE
        fitness = -mse_val
        
        if pop_stats:
            best_mse = pop_stats.get('best_mse', 1.0)
            avg_mse = pop_stats.get('avg_mse', 1.0)
            avg_size = pop_stats.get('avg_size', 20)
            
            # Dynamic penalty based on population state
            if mse_val < avg_mse:  # Better than average
                # Scale penalty based on how much better than average
                improvement_ratio = (avg_mse - mse_val) / avg_mse
                
                # Less penalty for better improvements
                penalty_scale = max(0.0001, 0.01 * (1 - improvement_ratio))
                
                # Only penalize if significantly larger than average
                if complexity > avg_size * 1.5:
                    size_penalty = penalty_scale * (complexity - avg_size) / avg_size
                    fitness -= size_penalty
                    
            # Special handling for near-optimal solutions
            if mse_val < best_mse * 1.1:  # Within 10% of best
                # Prefer simpler solutions when MSE is similar
                fitness -= 0.0001 * complexity / avg_size
        
        # Generation-based adjustments
        evolution_progress = generation / NUM_GENS
        
        # Early generations: encourage diversity
        if evolution_progress < 0.3:
            # Small bonus for unusual sizes (exploration)
            size_deviation = abs(complexity - 20) / 20
            fitness += 0.00001 * size_deviation
            
        # Late generations: focus on refinement
        elif evolution_progress > 0.7:
            # Bonus for very low MSE
            if mse_val < 0.001:
                fitness += 0.1 * (0.001 - mse_val)
                
        return fitness

    except Exception as e:
        return -1e30




#used done
def semantic_distance(ind1, ind2, x_data):
    # Evaluate both individuals on a sample of x_data and return an appropriate distance measure.
    y1 = np.array(gp.evaluate2(ind1, x_data))
    y2 = np.array(gp.evaluate2(ind2, x_data))
    return np.mean(np.abs(y1 - y2))





```

## Fitness & Semantic Functions

-## Fitness & Semantic Functions

- **`unified_compute_fitness(ind, generation=0, pop_stats=None)`**  
  Compute a single scalar fitness combining prediction quality and an adaptive complexity penalty.  
  - Base metric: negative MSE (`-mse`) from `gp.evaluate2(ind, x_data, ...)` — higher is better (less negative = lower error).  
  - Robustness: returns a large negative constant (`-1e30`) if evaluation yields `NaN`/`Inf` or an exception occurs.  
  - Adaptive complexity penalty: when `pop_stats` is provided (`best_mse`, `avg_mse`, `avg_size`) the function applies small, dynamic penalties for overly large trees — penalties scale down for individuals that improve on population averages and add a small simplicity bias for near-best solutions.  
  - Generation-aware tweaks: early generations (< 30% of `NUM_GENS`) get a tiny exploration bonus for unusual sizes; late generations (> 70%) favour refinement (bonus for very low MSE).  
  - Uses: fitness-based selection, complexity control during evolution, and automatic trade-off between accuracy and parsimony.  
  - I/O / complexity: inputs are `ind`, `generation`, optional `pop_stats`; output is a float fitness. Dominant cost is model evaluation `O(S)` for `S = len(x_data)` plus `O(n)` to compute tree size via `collect_nodes`.

- **`semantic_distance(ind1, ind2, x_data)`**  
  Measure behavioral (semantic) difference between two individuals.  
  - Implementation: evaluate both individuals on `x_data` and return the mean absolute error between outputs.  
  - Uses: diversity measures, niching, clustering or replacement rules based on behavioural similarity.  
  - I/O / complexity: inputs are two individuals and `x_data`; output is a scalar distance. Complexity is `O(S)` where `S` is number of samples in `x_data`.  
  - Caveat: cost scales with `x_data` size — consider subsampling `x_data` for frequent distance checks.




---


```python
# -------------------------------
# Helper functions for mutation and crossover
# -------------------------------
#usded done
def get_mutation_strategies(current_size, generation, num_gens):
    """Determine mutation strategies and their probabilities based on tree size."""
    evolution_progress = generation / num_gens
    
    # Base probabilities that change with evolution
    point_mut_prob = 0.3
    subtree_prob = 0.2
    
    if current_size < 15:
        # Small trees: more aggressive growth early on
        grow_prob = 0.4 * (1 - evolution_progress)
        shrink_prob = 0.1 + 0.3 * evolution_progress
    else:
        # Large trees: also adapt over time
        grow_prob = 0.3 * (1 - evolution_progress)  # Less growth than small trees
        shrink_prob = 0.2 + 0.3 * evolution_progress  # More shrinking
        
    strategies = [
        ("point_mutation", point_mut_prob),
        ("subtree_replacement", subtree_prob),
        ("grow", grow_prob),
        ("shrink", shrink_prob)
    ]
    
    # Normalize probabilities
    total_prob = sum(prob for _, prob in strategies)
    return [(name, prob/total_prob) for name, prob in strategies]


#used done
def select_mutation_strategy(strategies):
    """Select a mutation strategy based on probabilities."""
    strategy_names, probabilities = zip(*strategies)
    return np.random.choice(strategy_names, p=probabilities)


#used done
def select_node_for_mutation(all_nodes, mutation_type):
    """Select a node to mutate with bias toward leaf nodes for growth operations."""
    if mutation_type == "grow" and len(all_nodes) > 1:
        # Separate nodes into internal and leaf nodes
        leaf_nodes = [node for node in all_nodes if node.is_leaf]
        if leaf_nodes and np.random.rand() < 0.7:  # 70% chance to select a leaf node for growth
            return np.random.choice(leaf_nodes)
    
    return np.random.choice(all_nodes)

#used done
def replace_subtree(node, new_subtree, parent=None, parent_idx=None):
    """
    Replace a node's subtree with a new subtree, respecting arity constraints.
    
    Parameters:
    - node: The node to replace
    - new_subtree: The new subtree to use
    - parent: The parent node (if known)
    - parent_idx: The index of node in parent's successors (if known)
    
    Returns:
    - True if replacement was successful, False otherwise
    """
    # If we have direct parent access, we can replace the entire node
    if parent is not None and parent_idx is not None:
        parent_successors = list(parent.successors)
        parent_successors[parent_idx] = new_subtree
        try:
            parent.successors = parent_successors
            return True
        except AssertionError:
            return False
    
    # If node and new_subtree have the same number of successors, we can replace content
    if len(node.successors) == len(new_subtree.successors):
        # Copy operator and data
        if hasattr(node, '_op') and hasattr(new_subtree, '_op'):
            node._op = new_subtree._op
        
        if hasattr(node, '_data') and hasattr(new_subtree, '_data'):
            node._data = new_subtree._data
            
        if hasattr(node, 'name') and hasattr(new_subtree, 'name'):
            node.name = new_subtree.name
        
        # Copy successors one by one
        for i, successor in enumerate(new_subtree.successors):
            node_successors = list(node.successors)
            node_successors[i] = successor
            node.successors = node_successors
            
        return True
    
    return False

#used done
def find_parent_and_index(root, node, path=None):
    """Find the parent of a node and its index in the parent's successors."""
    if path is None:
        path = []
    
    # Check if any of root's successors is the target node
    for i, child in enumerate(root.successors):
        if child is node:
            return root, i
    
    # Recursively check all children
    for i, child in enumerate(root.successors):
        result = find_parent_and_index(child, node, path + [(root, i)])
        if result is not None:
            return result
    
    return None

#used done
def apply_point_mutation(ind, node, gp_instance, current_depth, max_depth):
    """Apply point mutation to a node - change only the operator or terminal value."""
    if not node.is_leaf:
        # For internal nodes, change the operator to another with same arity
        current_arity = len(node.successors)
        
        if current_arity == 1:
            compatible_ops = unary_operators
        elif current_arity == 2:
            compatible_ops = binary_operators
        else:
            return ind
        
        # Select a new operator (different from current if possible)
        if hasattr(node, '_op') and node._op in compatible_ops and len(compatible_ops) > 1:
            # Try to select a different operator
            available_ops = [op for op in compatible_ops if op != node._op]
            if available_ops:
                new_op = np.random.choice(available_ops)
            else:
                new_op = np.random.choice(compatible_ops)
        else:
            new_op = np.random.choice(compatible_ops)
        
        # Update the operator
        if hasattr(node, '_op'):
            node._op = new_op
        if hasattr(node, 'name'):
            # Update the name to match the new operator
            node.name = new_op.__name__ if hasattr(new_op, '__name__') else str(new_op)
            
    else:
        # For leaf nodes (terminals), modify the value
        if hasattr(node, '_data'):
            data = node._data 
            if isinstance(data, str) and data.startswith('x'):
                current_var_num = int(data[1:]) if len(data) > 1 else 0
                
                # Change to a different variable with 50% probability
                if np.random.rand() < 0.5:
                    num_variables = 5  
                    new_var_num = np.random.choice([i for i in range(num_variables) if i != current_var_num])
                    node._data = f'x{new_var_num}'
            else:
                
                try:
                    current_val = float(data)
                    # Add Gaussian noise
                    perturbation = np.random.normal(0, 0.1 * abs(current_val) + 0.1)
                    new_val = current_val + perturbation
                    node._data = str(new_val)
                except:
                    # If conversion fails, leave it unchanged
                    pass
    
    return ind


#used done
def apply_subtree_replacement(ind, node, gp_instance, generation, current_depth, max_depth):
    """Replace node with a new subtree, respecting arity constraints."""
    if current_depth >= max_depth:
        return ind
    
    # Find parent and index
    parent_info = find_parent_and_index(ind, node)
    
    # Calculate new subtree size based on evolution progress
    evolution_progress = generation / NUM_GENS
    
    # Start small, grow larger as evolution progresses
    min_size = 2
    max_size = 3 + int(evolution_progress * 5)  # Grows from 3 to 8
    new_size = np.random.randint(min_size, max_size + 1)
    
    # Ensure we don't create too deep trees
    depth_remaining = max_depth - current_depth
    if depth_remaining < 3:  # If we're near max depth, create smaller subtrees
        new_size = min(new_size, depth_remaining + 1)
    
    # Try up to 5 times to create a compatible subtree
    for attempt in range(5):
        new_subtree = gp_instance.create_individual(new_size)
        
        # Check if the new subtree would exceed depth limit
        new_subtree_depth = get_tree_depth(new_subtree)
        if current_depth + new_subtree_depth > max_depth:
            continue  # Try again with potentially different structure
        
        # If we're replacing the root (no parent), just return the new subtree
        if parent_info is None and node is ind:
            return new_subtree
        
        # If we have parent info, try direct replacement
        if parent_info:
            parent, idx = parent_info
            parent_successors = list(parent.successors)
            parent_successors[idx] = new_subtree
            try:
                parent.successors = parent_successors
                return ind
            except AssertionError:
                continue  # Try again with a new subtree
        
        # If no parent info but same arity, try content replacement
        if len(node.successors) == len(new_subtree.successors):
            success = replace_subtree(node, new_subtree)
            if success:
                return ind
    
    # If all attempts failed, return unchanged individual
    return ind

#used done
def apply_grow_mutation(ind, node, gp_instance, generation, current_depth, max_depth):
    """Add complexity to the tree by growing a subtree, respecting arity constraints."""
    if current_depth >= max_depth:
        return ind
    
    # Calculate size for new subtree based on generation
    evolution_progress = generation / NUM_GENS
    min_growth = 2
    max_growth = min(5, 2 + int(evolution_progress * 3))  # Grows from 2-5
    new_size = np.random.randint(min_growth, max_growth + 1)
    
    # Ensure we don't exceed depth limit
    depth_budget = max_depth - current_depth
    
    if node.is_leaf:
        # For leaves, we must replace via parent
        parent_info = find_parent_and_index(ind, node)
        if not parent_info:
            return ind
            
        parent, idx = parent_info
        target_node = node
        parent_to_modify = parent
        child_idx = idx
    else:
        # For non-leaves, replace one of its children
        if not node.successors:
            return ind
            
        child_idx = np.random.randint(0, len(node.successors))
        target_node = node.successors[child_idx]
        parent_to_modify = node
    
    # Try to create a compatible subtree
    for attempt in range(5):
        new_subtree = gp_instance.create_individual(new_size)
        
        # Check depth constraint
        new_subtree_depth = get_tree_depth(new_subtree)
        if new_subtree_depth > depth_budget:
            continue
        
        # Try to replace
        try:
            parent_successors = list(parent_to_modify.successors)
            parent_successors[child_idx] = new_subtree
            parent_to_modify.successors = parent_successors
            return ind
        except AssertionError:
            continue
    
    return ind


#used done
def apply_shrink_mutation(ind, gp_instance, node):
    """Simplify part of the tree by replacing with a simpler subtree."""
    # Can't shrink a leaf
    if node.is_leaf:
        return ind
    
    # If this is the root and has children, replace root with one of its children
    if node is ind and node.successors:
        # Return a random child as the new root
        return np.random.choice(node.successors)
    
    # For non-root nodes, find parent
    parent_info = find_parent_and_index(ind, node)
    if not parent_info:
        return ind
        
    parent, idx = parent_info
    
    # Choose replacement strategy
    if node.successors and np.random.rand() < 0.8:  # 80% chance to use a child
        # Replace with one of node's children (promotes existing structure)
        replacement = np.random.choice(node.successors)
    else:
        # Replace with a new small terminal
        replacement = gp_instance.create_individual(1)  # Create a leaf
    
    # Perform replacement
    try:
        parent_successors = list(parent.successors)
        parent_successors[idx] = replacement
        parent.successors = parent_successors
    except AssertionError:
        pass  # If replacement fails, return unchanged
    
    return ind

#used done
def select_crossover_point(nodes, growth_bias):
    """Select a crossover point with preference for internal nodes in later generations."""
    # Skip root node
    if len(nodes) <= 1:
        return None
    
    # Separate internal nodes (with children) from leaf nodes
    internal_nodes = [n for n in nodes[1:] if not n.is_leaf]
    
    # If we have internal nodes, use them with higher probability based on growth bias
    if internal_nodes and np.random.rand() < growth_bias:
        return np.random.choice(internal_nodes)
    else:
        return np.random.choice(nodes[1:])  # Skip root

#used done
def swap_subtrees(parent1, parent2, point1, point2):
    """Swap subtrees between two parents."""
    # Get index of crossover points
    idx1 = parent1.successors.index(point1)
    idx2 = parent2.successors.index(point2)
    
    # Swap subtrees
    successors1 = parent1.successors[:]
    successors2 = parent2.successors[:]
    successors1[idx1], successors2[idx2] = point2, point1
    parent1.successors = successors1
    parent2.successors = successors2

#used done
def is_valid_depth(child1, child2, generation, num_gens):
    """Check if children have valid depths, with deterministic adaptive relaxation."""
    depth1 = get_tree_depth(child1)
    depth2 = get_tree_depth(child2)
    
    # Deterministically increase allowed depth as evolution progresses
    evolution_progress = generation / num_gens
    max_allowed_depth = MAX_TREE_DEPTH + int(2 * evolution_progress)
    
    return depth1 <= max_allowed_depth and depth2 <= max_allowed_depth
```



## Mutation & Crossover Helpers

- **`get_mutation_strategies(current_size, generation, num_gens)`**  
  Compute mutation operators and their probabilities conditioned on tree size and evolution progress.  
  - Returns a normalized list of strategy-probability pairs (point, subtree, grow, shrink).  
  - Encourages growth for small trees early and more shrinking for large/late-stage trees.  
  - Used by the mutation scheduler to adapt exploration/exploitation over generations.

- **`select_mutation_strategy(strategies)`**  
  Sample a mutation strategy from a probability distribution.  
  - Input: list of `(name, prob)` pairs. Output: chosen strategy name.  
  - Simple utility used by the main mutation routine.

- **`select_node_for_mutation(all_nodes, mutation_type)`**  
  Pick a node to mutate with bias towards leaves for growth operations.  
  - Prefers leaf nodes when `mutation_type == "grow"` (configurable probability), otherwise samples uniformly.  
  - Used to target sensible locations for grow/shrink/point mutations.

- **`replace_subtree(node, new_subtree, parent=None, parent_idx=None)`**  
  Replace a node's subtree with `new_subtree`, respecting arity and parent constraints.  
  - If parent and index provided, replaces by reassigning parent's successors.  
  - Otherwise attempts an in-place content/successor swap when arities match.  
  - Returns `True` on success, `False` otherwise. Useful for safe subtree swaps without breaking tree invariants.

- **`find_parent_and_index(root, node, path=None)`**  
  Locate the parent of `node` and the index within the parent's successors.  
  - Traverses the tree and returns `(parent, index)` or `None` if not found.  
  - Used by mutation/crossover operators that need parent access for replacements.

- **`apply_point_mutation(ind, node, gp_instance, current_depth, max_depth)`**  
  Apply a local operator/terminal change at `node` (operator swap or terminal perturbation).  
  - For internal nodes: replace the operator with another of the same arity and update the name.  
  - For leaves: mutate variables (switch `x#`) or perturb constants.  
  - Returns the (possibly modified) individual. Used for fine-grained exploration.

- **`apply_subtree_replacement(ind, node, gp_instance, generation, current_depth, max_depth)`**  
  Replace `node` with a newly generated subtree while respecting depth/arity constraints.  
  - New subtree size adapts with evolution progress; multiple attempts are tried to satisfy depth limits.  
  - Handles root replacement, parent-index replacement, and content-based replacement when compatible.  
  - Returns the updated individual or the original if replacement fails.

- **`apply_grow_mutation(ind, node, gp_instance, generation, current_depth, max_depth)`**  
  Increase tree complexity by inserting a new subtree at/under `node`.  
  - Chooses a growth size based on generation progress and enforces depth budget.  
  - Replaces a leaf via its parent or inserts under a non-leaf child.  
  - Attempts several creations to avoid violating depth constraints.

- **`apply_shrink_mutation(ind, gp_instance, node)`**  
  Simplify the tree by replacing `node` with a smaller subtree or an existing child.  
  - Can replace the root with one of its children or swap a non-root node with a child or new terminal.  
  - Useful for parsimony pressure and recovering from bloat.

- **`select_crossover_point(nodes, growth_bias)`**  
  Choose a crossover point (prefers internal nodes later in evolution).  
  - Skips the root and uses `growth_bias` to favor internal nodes; otherwise samples non-root nodes uniformly.  
  - Used to control how disruptive crossover is across generations.

- **`swap_subtrees(parent1, parent2, point1, point2)`**  
  Exchange subtrees between two parents at specified crossover points.  
  - Locates indices of the points in their respective parents' successors and swaps them atomically.  
  - Core operation for subtree crossover.

- **`is_valid_depth(child1, child2, generation, num_gens)`**  
  Check depth constraints for offspring with deterministic adaptive relaxation.  
  - Computes depths and allows a small, generation-dependent depth increase (`MAX_TREE_DEPTH + int(2 * progress)`).  
  - Ensures children do not violate the (adaptively relaxed) maximum depth before acceptance.






---



```python

# -------------------------------
# Streamlined Selection, Mutation, and Crossover Operations
# -------------------------------
#used done
def _dominates(o1, o2):
    """
    Return True if objective‐vector o1 dominates o2.
    Both are tuples of floats to be minimised.
    """
    return all(a <= b for a, b in zip(o1, o2)) and any(a < b for a, b in zip(o1, o2))

def fast_nondominated_sort(pop, objectives):
    """
    pop: list of individuals
    objectives: list of tuples (obj1, obj2) for each individual
    Returns: list of fronts, each front is a list of indices into pop
    """
    N = len(pop)
    S = [ [] for _ in range(N) ]     # S[p] = list of individuals p dominates
    n = [ 0 for _ in range(N) ]      # n[p] = how many dominate p
    fronts = [ [] ]

    for p in range(N):
        for q in range(N):
            if p == q: continue
            if _dominates(objectives[p], objectives[q]):
                S[p].append(q)
            elif _dominates(objectives[q], objectives[p]):
                n[p] += 1
        if n[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    # the last front will be empty
    return fronts[:-1]


def crowding_distance(front, objectives):
    """
    front: list of indices into the population
    objectives: full list of objective‐tuples
    Returns: dict mapping index -> crowding distance
    """
    distance = {p: 0.0 for p in front}
    num_obj = len(objectives[0])

    for m in range(num_obj):
        # sort front by the m-th objective
        front_sorted = sorted(front, key=lambda p: objectives[p][m])
        min_val = objectives[front_sorted[0]][m]
        max_val = objectives[front_sorted[-1]][m]

        # assign infinite distance to extremes
        distance[front_sorted[0]] = distance[front_sorted[-1]] = float("inf")

        if max_val == min_val:
            # all equal; skip internal distances
            continue

        # for each interior point, add normalized objective‐range contribution
        for i in range(1, len(front_sorted) - 1):
            prev_obj = objectives[front_sorted[i - 1]][m]
            next_obj = objectives[front_sorted[i + 1]][m]
            distance[front_sorted[i]] += (next_obj - prev_obj) / (max_val - min_val)

    return distance


def nsga2_parent_selection(pop, num_parents, generation, pop_stats):
    """
    Select `num_parents` parents from `pop` via NSGA-II.
    - primary objective: minimize (–fitness)
    - secondary objective: minimize complexity = tree size
    """

    # 1) Compute objectives for each individual
    objectives = []
    for ind in pop:
        # fitness is higher == better, so we invert to get a "minimize" objective
        fit = unified_compute_fitness(ind, generation, pop_stats)
        complexity = len(collect_nodes(ind))
        objectives.append( ( -fit, complexity ) )

    # 2) Fast non‐dominated sort
    fronts = fast_nondominated_sort(pop, objectives)

    # 3) Fill parents by front, using crowding distance to break ties
    selected = []
    for front in fronts:
        if len(selected) + len(front) <= num_parents:
            # take all of this front
            selected.extend(front)
        else:
            # need only a subset: sort by descending crowding‐distance
            cd = crowding_distance(front, objectives)
            # sort indices by cd, largest first
            front_sorted = sorted(front, key=lambda p: cd[p], reverse=True)
            n_needed = num_parents - len(selected)
            selected.extend(front_sorted[:n_needed])
            break

    # finally, return the actual individual objects
    return [ copy.deepcopy(pop[i]) for i in selected ]


def lexicase_select(pop, errors):
    """
    Select one parent by lexicase:
      pop     : list of individuals
      errors  : dict mapping each individual -> 1D array of case-errors
    Returns a single individual.
    """
    # number of test cases / data points
    M = next(iter(errors.values())).shape[0]
    candidates = pop.copy()
    
    # random ordering of the M cases
    for case in np.random.permutation(M):
        # find the best (minimum) error on this case
        best_err = min(errors[ind][case] for ind in candidates)
        # filter out anyone who isn’t equally best
        candidates = [ind for ind in candidates if errors[ind][case] == best_err]
        # if only one left, stop early
        if len(candidates) == 1:
            break
    
    # if multiple remain after all cases, pick one at random
    return np.random.choice(candidates)


#used done
def enhanced_mutate(ind, gp_instance, generation):
    """
    Unified mutation function that handles all mutation strategies.
    
    Parameters:
    - ind: The individual to mutate
    - gp_instance: The GP system instance
    - generation: Current generation number
    """
    # Copy the individual to avoid modifying the original
    ind_copy = copy.deepcopy(ind)
    
    # Calculate current size and tree depth
    current_size = len(collect_nodes(ind_copy))
    current_depth = get_tree_depth(ind_copy)
    
    # Growth factor increases with generation
    growth_factor = min(0.8, generation / NUM_GENS)
    
    # Get mutation strategies with appropriate probabilities
    strategies = get_mutation_strategies(current_size, generation, NUM_GENS)
    
    # Select a mutation strategy
    strategy = select_mutation_strategy(strategies)
    
    # Get all nodes for potential mutation
    all_nodes = collect_nodes(ind_copy)
    
    # Select a node to mutate, with bias toward appropriate nodes for the strategy
    node = select_node_for_mutation(all_nodes, strategy)
    
    # Apply the selected mutation strategy
    if strategy == "point_mutation":
        ind_copy = apply_point_mutation(ind_copy, node, gp_instance, current_depth, MAX_TREE_DEPTH)
    elif strategy == "subtree_replacement":
        ind_copy = apply_subtree_replacement(ind_copy, node, gp_instance, generation, current_depth, MAX_TREE_DEPTH)
    elif strategy == "grow":
        ind_copy = apply_grow_mutation(ind_copy, node, gp_instance, generation, current_depth, MAX_TREE_DEPTH)
    elif strategy == "shrink":
        ind_copy = apply_shrink_mutation(ind_copy, gp_instance, node)
    
    
    return ind_copy


#used done
def growth_enhanced_crossover(parent1, parent2, generation):
    """Performs crossover between two parents with enhanced growth potential."""
    # Make deep copies to avoid modifying the parents
    child1 = copy.deepcopy(parent1)
    child2 = copy.deepcopy(parent2)
    
    # Calculate growth bias
    evolution_progress = generation / NUM_GENS
    growth_bias = min(0.8, 0.3 + evolution_progress * 0.5)
    
    # Collect nodes from both children
    nodes1 = collect_nodes(child1)
    nodes2 = collect_nodes(child2)
    
    # Select crossover points
    point1 = select_crossover_point(nodes1, growth_bias)
    point2 = select_crossover_point(nodes2, growth_bias)
    
    if point1 is None or point2 is None:
        return child1, child2
    
    # Find parents of crossover points
    parent1_info = find_parent_and_index(child1, point1)
    parent2_info = find_parent_and_index(child2, point2)
    
    if parent1_info is None or parent2_info is None:
        return child1, child2
    
    parent1_node, idx1 = parent1_info
    parent2_node, idx2 = parent2_info
    
    # Perform crossover by swapping subtrees
    try:
        successors1 = list(parent1_node.successors)
        successors2 = list(parent2_node.successors)
        
        # Swap the subtrees
        successors1[idx1], successors2[idx2] = point2, point1
        
        parent1_node.successors = successors1
        parent2_node.successors = successors2
        
        # Validate depth constraints
        if not is_valid_depth(child1, child2, generation, NUM_GENS):
            # Crossover created invalid trees, return originals
            # Don't create new individuals, just return copies of parents
            return copy.deepcopy(parent1), copy.deepcopy(parent2)
            
    except (AssertionError, Exception) as e:
        # If crossover fails, return copies of originals
        return copy.deepcopy(parent1), copy.deepcopy(parent2)
    
    return child1, child2



```

## Streamlined Selection, Mutation, and Crossover Operations

- **`_dominates(o1, o2)`**  
  Check Pareto dominance between two objective tuples (minimisation).  
  - Returns `True` iff `o1` is no worse in all objectives and strictly better in at least one.  
  - Used by non-dominated sorting.

- **`fast_nondominated_sort(pop, objectives)`**  
  Partition population into Pareto fronts (NSGA-II style).  
  - Input: `pop` and `objectives` (list of objective-tuples).  
  - Output: list of fronts (each a list of indices).  
  - Core of multi-objective parent selection.

- **`crowding_distance(front, objectives)`**  
  Compute crowding distances for individuals within a front.  
  - Returns a map index → crowding distance used to prefer diverse solutions at ties.  
  - Extremes get infinite distance; internal points receive normalized sums.

- **`nsga2_parent_selection(pop, num_parents, generation, pop_stats)`**  
  Select parents using NSGA-II (minimise `-fitness` and complexity).  
  - Builds objectives via `unified_compute_fitness` and tree size, sorts by fronts, breaks ties with crowding distance.  
  - Returns deep-copied individuals ready for variation.

- **`lexicase_select(pop, errors)`**  
  Single-parent selection by lexicase filtering across test-cases.  
  - Random case order; iteratively keep only best-on-case candidates; pick random if multiple remain.  
  - Useful for case-wise specialization and maintaining behavioral diversity.

- **`enhanced_mutate(ind, gp_instance, generation)`**  
  Unified mutation dispatcher that picks a strategy and applies it.  
  - Copies the individual, computes current size/depth, samples a strategy, selects a node, and applies the corresponding mutation.  
  - Centralises mutation logic and adaptive behaviour.

- **`growth_enhanced_crossover(parent1, parent2, generation)`**  
  Subtree crossover with a growth bias and depth validation.  
  - Chooses crossover points with a generation-dependent growth bias, swaps subtrees and rejects offspring that violate adaptive depth limits (returns originals in that case).  
  - Returns `(child1, child2)` ready for evaluation.

---







```python
#used done
def calculate_population_diversity(population, sample_size=None):
    """
    Calculate population diversity using semantic distance between individuals.
    
    Returns a diversity score between 0 and 1.
    """
    if len(population) <= 1:
        return 0.0
        
    # Sample for efficiency if population is large
    if sample_size and sample_size < len(population):
        individuals = random.sample(population, sample_size)
    else:
        individuals = population
    
    n = len(individuals)
    
    # Pre-compute evaluations for efficiency
    evaluations = []
    for ind in individuals:
        try:
            eval_result = np.array(gp.evaluate2(ind, x_data, variable_names=[f'x{i}' for i in range(x_data.shape[1])]))
            evaluations.append(eval_result)
        except:
            evaluations.append(None)
    
    # Calculate pairwise distances
    distances = []
    for i in range(n):
        for j in range(i+1, n):
            if evaluations[i] is not None and evaluations[j] is not None:
                distance = np.mean(np.abs(evaluations[i] - evaluations[j]))
                distances.append(distance)
    
    if not distances:
        return 0.0
    
    # Use percentile-based normalization for robustness
    avg_distance = np.mean(distances)
    # Normalize using 90th percentile to avoid outliers affecting the scale
    scale = np.percentile(distances, 90) if distances else 1.0
    
    return min(1.0, avg_distance / (scale + 1e-6))

#used done
def enhanced_diversity_injection(population, gp_instance, generation):
    """
    Inject diversity into the population with adaptive strategies.
    """
    # Calculate current population statistics
    sizes = [len(collect_nodes(ind)) for ind in population]
    avg_size = np.mean(sizes)
    max_size = max(sizes)
    min_size = min(sizes)
    
    # Calculate diversity
    sample_size = min(30, len(population))  # Increased sample for better estimate
    diversity = calculate_population_diversity(population, sample_size)
    
    # Adaptive thresholds
    evolution_progress = generation / NUM_GENS
    
    # Diversity threshold decreases over time (more tolerant of convergence)
    diversity_threshold = 0.4 * (1 - evolution_progress * 0.5)  # 0.4 to 0.2
    
    # Size threshold increases over time (expect larger trees)
    expected_avg_size = INITIAL_SIZE_MIN + evolution_progress * 15
    size_too_small = avg_size < expected_avg_size * 0.7
    
    # Determine if injection is needed
    need_diversity = diversity < diversity_threshold
    need_growth = evolution_progress > 0.3 and size_too_small
    
    if need_diversity or need_growth:
        # Adaptive replacement rate
        base_rate = 0.05
        if need_diversity and need_growth:
            replacement_rate = base_rate + 0.1 * evolution_progress
        elif need_growth:
            replacement_rate = base_rate + 0.05 * evolution_progress
        else:
            replacement_rate = base_rate
            
        num_to_replace = max(1, int(replacement_rate * len(population)))
        
        # Select individuals to replace
        if need_growth:
            # Prioritize small trees for replacement
            size_fitness_pairs = [(i, ind, len(collect_nodes(ind)), ind.fitness) 
                                for i, ind in enumerate(population)]
            
            # Sort by size first, then by fitness
            size_fitness_pairs.sort(key=lambda x: (x[2], x[3]))
            indices_to_replace = [x[0] for x in size_fitness_pairs[:num_to_replace]]
        else:
            # Replace lowest fitness individuals
            sorted_pop = sorted(enumerate(population), key=lambda x: x[1].fitness)
            indices_to_replace = [i for i, _ in sorted_pop[:num_to_replace]]
        
        # Create new individuals
        for idx in indices_to_replace:
            # Size range that grows with generation
            if need_growth:
                # Encourage larger trees
                new_min_size = int(avg_size * 0.8)
                new_max_size = int(max_size * 1.2)
            else:
                # Normal diversity injection
                new_min_size = INITIAL_SIZE_MIN + int(evolution_progress * 5)
                new_max_size = INITIAL_SIZE_MAX + int(evolution_progress * 10)
            
            # Ensure valid range
            new_min_size = max(INITIAL_SIZE_MIN, new_min_size)
            new_max_size = max(new_min_size + 1, new_max_size)
            
            size = np.random.randint(new_min_size, new_max_size + 1)
            new_ind = gp_instance.create_individual(size)
            new_ind.fitness = unified_compute_fitness(new_ind, generation)
            
            population[idx] = new_ind
        
        reason = []
        if need_diversity:
            reason.append(f"low diversity ({diversity:.3f})")
        if need_growth:
            reason.append(f"small trees (avg:{avg_size:.1f})")
            
        print(f"Generation {generation}: Injected {num_to_replace} individuals due to {' and '.join(reason)}")
    
    return population

```





## Diversity & Injection Utilities

- **`calculate_population_diversity(population, sample_size=None)`**  
  Compute a normalized population diversity score (0..1) using semantic distances.  
  - Evaluates individuals on `x_data` and computes pairwise mean absolute differences between outputs.  
  - Uses optional subsampling (`sample_size`) for efficiency; returns `0.0` for trivial or failed evaluations.  
  - Normalizes using a high-percentile scale (90th) to reduce outlier influence and returns `min(1.0, avg/scale)`.  
  - Input: `population`, optional `sample_size`. Output: scalar diversity.  
  - Cost: `O(S * n^2)` for `n` sampled individuals and `S` samples per evaluation (so subsample when used frequently).  
  - Use: monitoring population behaviour, triggering diversity-preserving interventions.

- **`enhanced_diversity_injection(population, gp_instance, generation)`**  
  Adaptively inject new individuals to maintain behavioural and structural diversity.  
  - Computes current size statistics and diversity (via `calculate_population_diversity`).  
  - Applies generation-aware thresholds: diversity tolerance decays over time; expected average size grows with evolution progress.  
  - Decides whether to inject (replace) a small fraction of the population and adapts replacement rate based on whether growth and/or diversity are needed.  
  - Replacement policy: prefer small/low-fitness individuals when growth is needed; otherwise replace lowest-fitness individuals.  
  - New individual sizes are chosen from generation-dependent ranges; new individuals are created with `gp_instance.create_individual()` and given an initial fitness via `unified_compute_fitness`.  
  - Returns the possibly modified `population`.  
  - Cost: dominated by diversity evaluation and individual creation; tuned to be conservative (small replacement rates).  
  - Use: avoid premature convergence, encourage controlled bloat when beneficial, and maintain exploration throughout the run.

---


```python




# Try to include specialized solutions like sin(x0)
#used done
def try_create_special_solutions():
    """Try to create potential solutions directly."""
    special_solutions = []
    
    # Make sure we're using the correct variable naming convention
    # Check how many variables we have first
    num_vars = x_data.shape[1]
    
    # Create terminal nodes by directly instantiating Node with a string,
    # which, per the teacher library, creates a terminal.
    if num_vars >= 1:
        try:
            # Create sin(x0)
            x0_node = Node("x0")
            sin_node = Node(custom_sin, [x0_node], name="custom_sin")
            special_solutions.append(sin_node)
        except Exception as e:
            print(f"Error creating sin(x0): {e}")
    
    if num_vars >= 2:
        try:
            # Create x0 + x1 using the library's Node constructor for operators
            x0_node = Node("x0")
            x1_node = Node("x1")
            add_node = Node(operator.add, [x0_node, x1_node], name="add")
            special_solutions.append(add_node)
        except Exception as e:
            print(f"Error creating x0 + x1: {e}")
        
        try:
            # Create x0 * x1
            x0_node = Node("x0")
            x1_node = Node("x1")
            mul_node = Node(operator.mul, [x0_node, x1_node], name="mul")
            special_solutions.append(mul_node)
        except Exception as e:
            print(f"Error creating x0 * x1: {e}")
    
    if num_vars >= 1:
        try:
            # Create sin(cos(x0))
            x0_node = Node("x0")
            cos_node = Node(custom_cos, [x0_node], name="custom_cos")
            sin_node = Node(custom_sin, [cos_node], name="custom_sin")
            special_solutions.append(sin_node)
        except Exception as e:
            print(f"Error creating sin(cos(x0)): {e}")
    
    return special_solutions




```

## Specialized Seed Solutions

- **`try_create_special_solutions()`**  
  Generate a small set of hand-crafted candidate individuals (e.g. `sin(x0)`, `x0 + x1`, `x0 * x1`, `sin(cos(x0))`) to seed the population.  
  - Checks `x_data.shape[1]` to decide which templates are valid given the number of input variables.  
  - Builds `Node` objects directly using the library's API (terminals like `"x0"` and operator callables like `custom_sin`, `operator.add`).  
  - Catches and logs construction errors per-template to avoid crashing the run.  
  - Returns a list of ready-to-evaluate individuals (may be empty if construction fails).  
  - Use: warm-start the run with known useful structures, speed up early convergence, provide sanity-check baselines.  
  - Notes: depends on the teacher `Node` constructor and the `x#` naming convention — adjust if your variable naming differs.








```python




#used done
def run_streamlined_evolution():
    """
    Streamlined evolutionary algorithm with adaptive fitness function.
    """
    # Initialize history tracking
    history = {
        'best_fitness': [],
        'avg_fitness': [],
        'complexity': [],
        'diversity': [],
        'best_mse': [],  # Add MSE tracking
        'avg_mse': []    # Add average MSE tracking
    }
    
    # Track algorithm state
    state = {
        'stagnation_counter': 0,
        'last_best_fitness': float('-inf'),
        'growth_stagnation': 0,
        'max_size_seen': max(len(collect_nodes(ind)) for ind in population),
        'found_special_solution': False,
        'special_solution_gen': -1,
        'best_formula_found': "",
    }
    
    # Initialize population statistics
    pop_stats = {'best_mse': float('inf'), 'avg_mse': float('inf'), 'avg_size': 20}
    
    # Define semantic threshold if not already defined
    MIN_SEMANTIC_THRESHOLD = 0.01
    
    # Evaluate initial population with pop_stats
    for ind in population:
        ind.fitness = unified_compute_fitness(ind, 0, pop_stats)
    
    # Sort initial population by fitness
    population_copy = sorted(population, key=lambda ind: ind.fitness, reverse=True)
    
    # Main evolutionary loop
    for gen in tqdm(range(NUM_GENS), desc="Generations", leave=True):
        # ---- PHASE 0: Update Population Statistics ----
        mse_values = []
        sizes = []
        for ind in population_copy:
            try:
                pred = gp.evaluate2(ind, x_data, variable_names=[f'x{i}' for i in range(x_data.shape[1])])
                mse = np.mean((pred - y_true) ** 2)
                mse_values.append(mse)
                sizes.append(len(collect_nodes(ind)))
            except:
                pass
                
        if mse_values:
            pop_stats['best_mse'] = min(mse_values)
            pop_stats['avg_mse'] = np.mean(mse_values)
            pop_stats['avg_size'] = np.mean(sizes)
        
        # ---- PHASE 1: Adaptive Offspring Size ----
        offspring_size = OFFSPRING_NUM
        
        # Increase offspring if stagnating
        if state['stagnation_counter'] > 10:
            offspring_size = min(int(OFFSPRING_NUM * 1.5), POP_SIZE)
            
        if state['growth_stagnation'] > 8:
            offspring_size = min(int(offspring_size * 1.2), POP_SIZE)
        
        # ---- PHASE 2: Diversity Injection ----
        population_copy = enhanced_diversity_injection(population_copy, gp, gen)
        
        # Build per‐case error dict for lexicase
        errors = {}
        for ind in population_copy:
            pred = np.array(
                gp.evaluate2(
                    ind,
                    x_data,
                    variable_names=[f'x{i}' for i in range(x_data.shape[1])]
                )
            )
            errors[ind] = (pred - y_true) ** 2  # squared‐error on each sample


        # ---- PHASE 3: Generate Offspring ----
        new_offspring = []
        attempts = 0
        max_attempts = offspring_size * 3

        while len(new_offspring) < offspring_size and attempts < max_attempts:
            attempts += 1

            # Select parents via lexicase
            parent1 = lexicase_select(population_copy, errors)

            if np.random.rand() < CROSSOVER_PROB:
                # Crossover
                parent2 = lexicase_select(population_copy, errors)
                child1, child2 = growth_enhanced_crossover(parent1, parent2, gen)

                # Semantic‐repair if too similar
                if semantic_distance(child1, parent1, x_data) < MIN_SEMANTIC_THRESHOLD:
                    child1 = enhanced_mutate(child1, gp, gen)
                if semantic_distance(child2, parent2, x_data) < MIN_SEMANTIC_THRESHOLD:
                    child2 = enhanced_mutate(child2, gp, gen)

                new_offspring.extend([child1, child2])
            else:
                # Mutation only
                mutant = enhanced_mutate(parent1, gp, gen)
                mutation_attempts = 0
                while (semantic_distance(mutant, parent1, x_data) < MIN_SEMANTIC_THRESHOLD
                    and mutation_attempts < 3):
                    mutant = enhanced_mutate(mutant, gp, gen)
                    mutation_attempts += 1

                new_offspring.append(mutant)

        # Trim to exact offspring size
        new_offspring = new_offspring[:offspring_size]
        
        # ---- PHASE 4: Evaluate Offspring with Population Statistics ----
        for ind in new_offspring:
            ind.fitness = unified_compute_fitness(ind, gen, pop_stats)
        
        # ---- PHASE 5: Selection ----
        # Combine populations
        combined_pop = population_copy + new_offspring
        # keep exactly POP_SIZE individuals, balancing fitness vs. complexity
        population_copy = nsga2_parent_selection(
            combined_pop,
            num_parents=POP_SIZE,
            generation=gen,
            pop_stats=pop_stats
        )

        # Ensure population sorted by fitness for stats
        population_copy.sort(key=lambda ind: ind.fitness, reverse=True)
        
        # ---- PHASE 6: Compute Statistics ----
        best_ind = population_copy[0]
        best_fitness = best_ind.fitness
        avg_fitness = np.mean([ind.fitness for ind in population_copy])
        best_complexity = len(collect_nodes(best_ind))
        
        sizes = [len(collect_nodes(ind)) for ind in population_copy]
        current_max_size = max(sizes)
        current_avg_size = np.mean(sizes)
        
        diversity = calculate_population_diversity(population_copy, sample_size=min(30, POP_SIZE))
        
        # Update history
        history['best_fitness'].append(best_fitness)
        history['avg_fitness'].append(avg_fitness)
        history['complexity'].append(best_complexity)
        history['diversity'].append(diversity)
        history['best_mse'].append(pop_stats['best_mse'])
        history['avg_mse'].append(pop_stats['avg_mse'])
        
        # ---- PHASE 7: Stagnation Detection ----
        # For negative fitness, improvement means more positive (closer to 0)
        fitness_improved = best_fitness > state['last_best_fitness'] + 1e-6
        
        if not fitness_improved:
            state['stagnation_counter'] += 1
        else:
            state['stagnation_counter'] = 0
            state['last_best_fitness'] = best_fitness
        
        # Size stagnation
        if current_max_size <= state['max_size_seen']:
            state['growth_stagnation'] += 1
        else:
            state['growth_stagnation'] = 0
            state['max_size_seen'] = current_max_size
        
        # ---- PHASE 8: Special Solution Detection ----
        best_formula = best_ind.long_name.lower()
        if not state['found_special_solution']:
            if "sin(x0)" in best_formula or "custom_sin(x0)" in best_formula:
                state['found_special_solution'] = True
                state['special_solution_gen'] = gen
                state['best_formula_found'] = best_formula
                tqdm.write(f"Found special solution at generation {gen}: {best_formula}")
        
        # ---- PHASE 9: Logging ----
        if gen % 2 == 0 or gen == NUM_GENS - 1:
            tqdm.write(f"\nGeneration {gen}:")
            tqdm.write(f"  Best Fitness: {best_fitness:.6f}")
            tqdm.write(f"  Best MSE: {pop_stats['best_mse']:.6e}")
            tqdm.write(f"  Avg MSE: {pop_stats['avg_mse']:.6e}")
            tqdm.write(f"  Tree sizes - Min: {min(sizes)}, Avg: {current_avg_size:.1f}, Max: {current_max_size}")
            tqdm.write(f"  Diversity: {diversity:.3f}")
            tqdm.write(f"  Best Formula: {best_ind.long_name}")  # full formula shown
            
            #new addition
            best_ind.draw()
    
    return (population_copy, history['best_fitness'], history['avg_fitness'], 
            history['complexity'], history['diversity'], state['found_special_solution'], 
            state['special_solution_gen'], state['best_formula_found'])






def unified_compute_fitness_with_penalty(ind, generation, penalty_factor):
    """
    Compute fitness with a specific penalty factor instead of using global.
    """
    #ind = validate_and_fix_tree(ind)
    
    try:
        pred = gp.evaluate2(ind, x_data, variable_names=[f'x{i}' for i in range(x_data.shape[1])])
        pred = np.array(pred)
        
        if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
            return -1e30
        
        mse_val = np.mean((pred - y_true) ** 2)
        complexity = len(collect_nodes(ind))
        
        # Use passed penalty factor instead of global
        penalty_weight = penalty_factor * max(0.1, 1.0 - generation / NUM_GENS)
        total_penalty = penalty_weight * complexity
        
        fitness = -(mse_val + total_penalty)
        return fitness
        
    except Exception as e:
        return -1e30

```


## `run_streamlined_evolution`: A Detailed Walkthrough

This function orchestrates the full symbolic regression run using Genetic Programming (GP). It integrates adaptive mechanisms for diversity preservation, semantic novelty checks, stagnation detection, and special-solution monitoring. Below we break down its structure and behaviour step by step.

---

### 1. Initialization & State Tracking

- **History Dictionary**  
  Records key metrics across generations:  
  - `best_fitness`, `avg_fitness` → performance curves  
  - `complexity` → structural size of best individual  
  - `diversity` → semantic spread in population  
  - `best_mse`, `avg_mse` → error metrics for analysis  

- **State Dictionary**  
  Tracks the algorithm’s health:  
  - `stagnation_counter` → consecutive generations without fitness improvement  
  - `last_best_fitness` → most recent best score  
  - `growth_stagnation` → consecutive gens without size growth  
  - `max_size_seen` → largest tree so far  
  - `found_special_solution`, `special_solution_gen`, `best_formula_found` → flags for detecting known formulas (e.g., `sin(x0)`)  

- **Initial Evaluation**  
  Each individual is scored with `unified_compute_fitness`. The population is then sorted by fitness.

---

### 2. Main Evolutionary Loop

The loop runs for `NUM_GENS` generations, structured into nine phases.

---

#### Phase 0: Update Population Statistics

- Compute per-individual MSE and tree size.  
- Update `pop_stats` with current `best_mse`, `avg_mse`, and `avg_size`.  
- These stats guide adaptive penalties in `unified_compute_fitness`.

---

#### Phase 1: Adaptive Offspring Size

- Base offspring count = `OFFSPRING_NUM`.  
- If stagnation > 10 gens → offspring ×1.5 (up to `POP_SIZE`).  
- If growth stagnation > 8 gens → offspring ×1.2.  
- Expands search when exploration stalls.

---

#### Phase 2: Diversity Injection

- Calls `enhanced_diversity_injection` to replace converged/undersized trees.  
- Injection reasons:  
  - **Low diversity** → population semantically too similar.  
  - **Small trees** → structural undergrowth late in evolution.  

---

#### Phase 3: Build Error Profiles

- For each individual, compute per-sample squared error.  
- Stored in `errors` dict for use in lexicase selection.  

---

#### Phase 4: Offspring Generation

- Loop until `offspring_size` reached (with attempt cap).  
- **Parent selection**: `lexicase_select`.  
- **Variation**:  
  - With `CROSSOVER_PROB`: do `growth_enhanced_crossover`.  
    - If children too semantically similar to parents → apply `enhanced_mutate`.  
  - Else: mutation only.  
    - Retry up to 3 times if semantics remain too close.  
- Ensures children are **novel**, not clones.

---

#### Phase 5: Evaluate Offspring

- Each child gets `fitness = unified_compute_fitness(...)` using current `pop_stats`.  
- Couples error accuracy with adaptive complexity control.

---

#### Phase 6: NSGA-II Selection

- Merge parents + offspring.  
- Apply `nsga2_parent_selection`:  
  - Objectives = `(-fitness, complexity)` (minimization).  
  - Uses Pareto fronts + crowding distance.  
- Ensures survival of both accurate and parsimonious solutions.

---

#### Phase 7: Compute Statistics

- Extract best individual and recompute:  
  - `best_fitness`, `avg_fitness`  
  - `best_complexity` and population size distribution  
  - `diversity` (semantic distance score)  
- Append metrics to history arrays for plotting.

---

#### Phase 8: Stagnation Detection

- **Fitness stagnation**: if best doesn’t improve >1e-6, increment counter.  
- **Growth stagnation**: if max tree size fails to increase, increment growth counter.  
- Triggers adaptive offspring scaling.

---

#### Phase 9: Special-Solution Detection

- Inspect `best_ind.long_name` for known target forms like `sin(x0)`.  
- If found, record generation and print discovery message.  
- Originally a debugging tool in early project phases (problem 1).

---

#### Phase 10: Logging

- Every 2 generations (and final one):  
  - Print best fitness, best/avg MSE, tree sizes, diversity, and best formula.  
  - Call `best_ind.draw()` to visualize the current champion.

---

### 3. Return Values

At the end, returns:  
1. Final `population`  
2. Histories of `best_fitness`, `avg_fitness`, `complexity`, `diversity`  
3. `found_special_solution` flag  
4. `special_solution_gen`  
5. `best_formula_found`

---

### Overall Objectives & Design Principles

1. **Adaptive Exploration** – offspring counts and injections respond to stagnation.  
2. **Balanced Objectives** – NSGA-II jointly optimizes accuracy and parsimony.  
3. **Semantic Novelty** – prevents wasted evaluations on near-clones.  
4. **Diversity Preservation** – injects novelty when population converges.  
5. **Diagnostics** – records all major signals for post-run analysis, with optional special-solution detection.

This loop is the **engine of the project**, integrating fitness evaluation, novelty checks, and adaptive heuristics to produce robust symbolic models.  



- **`unified_compute_fitness_with_penalty(ind, generation, penalty_factor)`**  
  Alternative fitness evaluator with explicit, user-controlled complexity penalty.  
  - **Process**:  
    1. Evaluates predictions of `ind` against `y_true` with `gp.evaluate2`.  
    2. Computes **mean squared error (MSE)**.  
    3. Calculates **complexity** as number of nodes in the tree.  
    4. Scales penalty as `penalty_factor * (1 – generation/NUM_GENS)` → penalty is stronger early, weaker late.  
    5. Fitness = `-(MSE + penalty_weight * complexity)`.  
    6. Returns `-1e30` if evaluation fails (`NaN`/`Inf`).  
  - **Differences vs. `unified_compute_fitness`**:  
    - Does not use adaptive population-level stats (e.g. `avg_mse`, `avg_size`).  
    - Instead applies a **fixed penalty factor** supplied by the user.  
  - **Use in project**: useful for controlled experiments on **parsimony pressure**, ablation studies, or debugging. Lets you directly test how different penalty strengths affect solution size vs. accuracy trade-offs.



---


```python
def main():
    """
    Main function to run the genetic programming algorithm.
    """
    # Set random seed for reproducibility
    np.random.seed(42)
    
    print(f"Loading problem {selected_problem}...")
    print(f"Data shape: x={x_data.shape}, y={y_true.shape}")
    
    # Initialize operators and GP system
    print("Initializing GP system...")
    global gp, population
    # Initialize the GP system
    """gp = DagGP(
        operators=operators,
        variables=x_data.shape[1],
        constants=np.linspace(-5, 5, 500)
    )"""
    
    # Initialize population with diverse individuals
    print("Initializing population...")
    population = []
    
    # Initialize with diverse sizes
    for _ in range(POP_SIZE):
        size = np.random.randint(INITIAL_SIZE_MIN, INITIAL_SIZE_MAX + 1)
        ind = gp.create_individual(size)
        ind.fitness = unified_compute_fitness(ind)
        population.append(ind)
    
    # Try to include specialized solutions
    print("Adding specialized solutions to population...")
    valid_solutions = []
    special_solutions = try_create_special_solutions()
    
    for solution in special_solutions:
        try:
            _ = gp.evaluate2(solution, x_data[:1], variable_names=[f'x{i}' for i in range(x_data.shape[1])])
            solution.fitness = unified_compute_fitness(solution)
            valid_solutions.append(solution)
        except Exception as e:
            print(f"Error evaluating solution: {e}")
    
    # Add valid solutions to the population
    for solution in valid_solutions:
        if len(population) >= POP_SIZE:
            lower_half = sorted(population, key=lambda ind: ind.fitness)[:POP_SIZE // 2]
            to_replace = np.random.choice(lower_half)
            population.remove(to_replace)
        population.append(solution)
    
    print(f"Initial population size: {len(population)}")
    
    # Run the evolutionary algorithm
    print("\nStarting evolutionary process...")
    (final_population, best_fitness_history, avg_fitness_history, 
     complexity_history, diversity_history, found_special_solution, 
     special_solution_gen, best_formula_found) = run_streamlined_evolution()    #-------------------------------------------------------------
    
    
    print("\nEvolution completed!")
    
    # Plot fitness evolution and population statistics
    print("Generating plots...")
    plt.figure(figsize=(15, 12))
    
    # Plot fitness evolution
    plt.subplot(3, 1, 1)
    plt.plot(best_fitness_history, label="Best Fitness")
    #plt.plot(avg_fitness_history, label="Average Fitness")
    if found_special_solution:
        plt.axvline(x=special_solution_gen, color='r', linestyle='--', 
                    label=f"{best_formula_found} found (gen {special_solution_gen})")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (negative MSE with penalty)")
    plt.title("Evolution of Fitness")
    plt.legend()
    plt.grid(True)
    
    # Plot complexity
    plt.subplot(3, 1, 2)
    plt.plot(complexity_history, label="Complexity (nodes)")
    plt.xlabel("Generation")
    plt.ylabel("Number of Nodes")
    plt.title("Complexity of Best Individual")
    plt.legend()
    plt.grid(True)
    
    # Plot diversity
    plt.subplot(3, 1, 3)
    plt.plot(diversity_history, label="Population Diversity", color="green")
    plt.xlabel("Generation")
    plt.ylabel("Diversity (semantic distance)")
    plt.title("Population Diversity")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f"evolution_problem_{selected_problem}.png")
    plt.show()
    
    # Visualize and Print the Best Individual
    best_individual = final_population[0]
    try:
        best_individual.draw()  # Leverage the teacher library's built-in draw method
        plt.title("Best GP Expression Tree")
        plt.savefig(f"best_tree_problem_{selected_problem}.png")
        plt.show()
    except Exception as e:
        print(f"Tree visualization failed: {e}")
    
    print("\nBest formula:", best_individual.long_name)
    
    # Compare Model Prediction vs Ground Truth
    predicted = gp.evaluate2(best_individual, x_data, 
                            variable_names=[f'x{i}' for i in range(x_data.shape[1])])
    plt.figure(figsize=(12, 6))
    plt.plot(predicted, label="GP Prediction", color="blue")
    plt.plot(y_true, label="True Data", color="red", linestyle="--")
    plt.xlabel("Data Index")
    plt.ylabel("Output")
    plt.title("GP Model Prediction vs Ground Truth")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"prediction_problem_{selected_problem}.png")
    plt.show()
    
    # Calculate MSE to evaluate solution quality
    mse = np.mean((np.array(predicted) - y_true) ** 2)
    print(f"\nMean Squared Error: {mse:.6f}")
    
    # Split data into training and validation sets
    split_index = int(0.8 * len(y_true))
    x_train = x_data[:split_index]
    x_validation = x_data[split_index:]
    y_train = y_true[:split_index]
    y_validation = y_true[split_index:]
    
    def evaluate_best(x):
        return gp.evaluate2(best_individual, x, variable_names=[f'x{i}' for i in range(x.shape[1])])
    
    pred_train = evaluate_best(x_train)
    pred_validation = evaluate_best(x_validation)
    
    # Print MSE using teacher's style
    train_mse = 100 * np.square(np.array(y_train) - np.array(pred_train)).sum() / len(y_train)
    validation_mse = 100 * np.square(np.array(y_validation) - np.array(pred_validation)).sum() / len(y_validation)
    
    print(f"MSE (train): {train_mse:g}")
    print(f"MSE (validation): {validation_mse:g}")
    
    # Save best solution information
    with open(f"solution_problem_{selected_problem}.txt", "w") as f:
        f.write(f"Best formula: {best_individual.long_name}\n")
        f.write(f"MSE (train): {train_mse:g}\n")
        f.write(f"MSE (validation): {validation_mse:g}\n")
        f.write(f"Complexity (nodes): {len(collect_nodes(best_individual))}\n")
        f.write(f"Final fitness: {best_individual.fitness}\n")
        if found_special_solution:
            f.write(f"Found {best_formula_found} at generation {special_solution_gen}\n")
    
    print("\nResults saved to files.")
    return best_individual

if __name__ == "__main__":
    best_solution = main()

```



## `main`: Execution Pipeline

This function is the **entry point** of the project. It sets up the GP system, runs the evolutionary algorithm, and produces both visual and textual outputs of the best solution found.

---

### 1. Setup

- **Random Seed**  
  - Fixes NumPy’s seed (`42`) to ensure reproducible runs.

- **Problem Loading**  
  - Prints problem ID and dataset shapes (`x_data`, `y_true`).

- **System Initialization**  
  - Prepares the GP system (`gp`) and creates an initial **population** of size `POP_SIZE`.  
  - Each individual is generated with a random size between `INITIAL_SIZE_MIN` and `INITIAL_SIZE_MAX` and evaluated with `unified_compute_fitness`.

---

### 2. Specialized Seeding

- Calls `try_create_special_solutions()` to generate handcrafted individuals (e.g. `sin(x0)`).  
- Evaluates and validates these candidates.  
- Injects them into the population by replacing weak individuals (bottom half), ensuring diversity and testing baseline expressions.

---

### 3. Run Evolution

- Calls **`run_streamlined_evolution()`**, which handles the entire GP process.  
- Captures outputs:  
  - Final population  
  - Fitness and diversity histories  
  - Special-solution detection flags

---

### 4. Post-Run Analysis & Visualization

- **Plots** (saved as `.png`):  
  - Fitness over generations (`best_fitness`, `avg_fitness`, markers for special solutions).  
  - Complexity of best individual (nodes).  
  - Semantic diversity of the population.  

- **Best Individual Tree**  
  - Uses `draw()` to visualize and save the final GP expression tree.  

- **Formula & Prediction Plot**  
  - Prints the formula string.  
  - Compares predicted outputs vs. ground truth across all data points.  
  - Saves prediction plot for inspection.

---

### 5. Evaluation Metrics

- **Global MSE**: computed on the full dataset.  
- **Train/Validation Split** (80/20):  
  - Evaluates MSE separately on training and validation subsets.  
  - Prints results in the same format as the teacher’s reference style.  

---

### 6. Save Results

- Writes results to `solution_problem_{id}.txt`:  
  - Best formula  
  - Train and validation MSE  
  - Complexity (node count)  
  - Final fitness  
  - Special solution discovery info (if applicable)  

---

### 7. Return Value

- Returns the **best individual** found.  
- When executed as `__main__`, assigns it to `best_solution`.

---

### Role in the Project

- Provides a **complete, end-to-end pipeline**:  
  1. Initialize GP system.  
  2. Seed population (random + handcrafted).  
  3. Run adaptive evolution.  
  4. Record and visualize progress.  
  5. Evaluate and save final results.  

It is the **driver function** that ties together all components: initialization, evolution, evaluation, and reporting.  


---

# RESULTS

| Problem | Population Size | Generations | Formula          | MSE   | Offspring Num | Init Size Min | Init Size Max   | Tournament Size |   
|---------|------|-------------|---------------|---------|----------------|----------------|----------------|------------------|
| 0     | 5000              | 200         |  add(x[0], mul(0.182591, min_op(x[1], 0.882941)))    |  1.8137e-05   |  1500                  | 1            | 25             |       250 |
| 1       | 50              | 10          | custom_sin(x[0])            |  7.12594e-32            | 75        | 1             | 25                        |   12              |
| 2       | 4000                        | 200                   | safe_div(mul(sinc(average(average(x[1], x[2]), x[0])), add(x[1], add(add(x[0], x[0]), add(add(average(-0.432716, add(average(average(average(sinc(relu(4.27964)), x[2]), add(sinc(custom_exp(x[1])), add(x[0], x[2]))), add(sinc(custom_exp(x[1])), add(x[0], x[2]))), add(x[0], x[2]))), x[2]), add(x[1], x[0]))))), relu(-0.0525263))       |  1.0057e+10       | 1200        | 1             | 15                         | 9              |
| 3       | 4000              | 200          | sub(add(safe_pow(x[0], 2.43372), swish(add(add(sub(safe_pow(custom_sin(2.43372), -1.63332), custom_tanh(x[2])), triangle_wave(x[0])), triangle_wave(x[0])))), add(add(safe_div(x[2], 4.74487), add(add(add(add(cube(x[1]), x[2]), x[2]), x[2]), -3.41421)), triangle_wave(safe_pow(cube(-4.64482), hard_sigmoid(-3.54927)))))      | 0.248057       | 1200  | 1             | 15                       |   9              |
| 4     | 4000                        | 200                  | add(mul(4.46473, custom_cos(x[1])), safe_sqrt(sub(4.46473, sub(sub(custom_exp(sub(custom_cos(x[1]), -2.64882)), mul(add(custom_cos(cube(2.06853)), sub(sub(custom_cos(x[1]), -2.64882), safe_sqrt(mul(4.46473, custom_cos(x[1]))))), custom_cos(sub(custom_cos(x[1]), -2.64882)))), mul(mul(custom_sin(mul(-0.0575288, add(mul(custom_exp(sub(custom_cos(x[1]), -2.64882)), -0.947974), sub(-2.64882, -2.64882)))), x[0]), custom_cos(custom_cos(custom_cos(sub(custom_cos(x[1]), -2.64882)))))))))                | 0.00445512               | 1200     | 1            | 15                     | 9              |
| 5     | 4000                                  | 200                  | return relu(-0.402701)           | 5.57281e-18                           | 1200           | 1            | 15                     | 9              |
| 6     | 4000              | 200         | add(x[1], average(average(average(sub(x[1], x[0]), average(x[1], sub(mod(mul(sub(x[1], x[0]), mul(-3.17909, triangle_wave(-2.0035))), sub(x[1], x[0])), x[0]))), mod(x[1], gaussian(-1.87344))), sub(x[1], x[0])))                     | 1.13731e-05                  | 1200     | 1            | 15                  | 9              |
| 7     | 4000              | 200         | safe_div(add(safe_sqrt(safe_div(average(-3.01401, x[0]), safe_sqrt(sub(min_op(min_op(x[0], safe_pow(x[0], safe_div(x[1], x[0]))), safe_pow(x[1], safe_div(x[1], x[0]))), x[1])))), 2.01851), custom_exp(sub(elu(sub(mul(x[0], x[1]), safe_div(safe_sqrt(safe_sqrt(x[1])), safe_sqrt(sub(x[0], x[1]))))), mul(x[0], x[1]))))               | 54.4802                       | 1200     | 1            | 15                  |  9              |
| 8     | 2000                        | 100         | mul(sub(sub(sub(sub(sub(average(safe_pow(leaky_relu(logit(triangle_wave(-0.270541)), safe_sqrt(4.01804)), safe_sqrt(x[5])), leaky_relu(logit(triangle_wave(safe_sqrt(x[5]))), x[5])), logit(safe_sqrt(average(sub(sub(sub(triangle_wave(safe_sqrt(x[5])), logit(safe_sqrt(average(max_op(x[1], 1.25251), logit(safe_sqrt(x[5])))))), logit(safe_sqrt(average(average(x[3], 4.01804), logit(safe_sqrt(x[5])))))), logit(x[5])), logit(sub(average(safe_pow(x[5], safe_sqrt(x[5])), leaky_relu(logit(max_op(x[1], 1.25251)), x[5])), logit(safe_sqrt(average(x[3], 4.01804))))))))), logit(safe_sqrt(average(sub(sub(logit(triangle_wave(safe_sqrt(x[5]))), logit(safe_sqrt(average(x[3], average(x[3], logit(triangle_wave(-0.270541))))))), logit(x[5])), logit(safe_sqrt(logit(safe_sqrt(average(max_op(x[1], 1.25251), logit(safe_sqrt(x[5]))))))))))), logit(x[5])), logit(safe_sqrt(average(sub(sub(sub(triangle_wave(-0.270541), logit(safe_sqrt(average(max_op(x[1], 1.25251), logit(safe_sqrt(x[5])))))), logit(safe_sqrt(average(max_op(x[1], 1.25251), logit(safe_sqrt(x[5])))))), logit(x[5])), logit(sub(average(safe_pow(x[5], safe_sqrt(x[5])), leaky_relu(logit(triangle_wave(safe_sqrt(x[5]))), x[5])), logit(safe_sqrt(average(x[3], 4.01804))))))))), logit(x[5])), mul(3.73747, x[5]))                    | 535857                  | 600     | 1            | 15                      |  9              |




---

**Graphs**

## Problem 0
![x0  ](results/problems/problem0/x0.png)
![x1  ](results/problems/problem0/x1.png)
![x1  ](results/problems/problem0/3d.png)

## Problem 1 
![x0  ](results/problems/problem1/x0.png)

## Problem 2
![x0  ](results/problems/problem2/x0.png)
![x1  ](results/problems/problem2/x1.png)
![x0  ](results/problems/problem2/x2.png)
![x1  ](results/problems/problem2/3d.png)


## Problem 3
![x0  ](results/problems/problem3/x0.png)
![x1  ](results/problems/problem3/x1.png)
![x0  ](results/problems/problem3/x2.png)
i fixed x2 to its median value for this 3d image
![x1  ](results/problems/problem3/3d.png)


## Problem 4
![x0  ](results/problems/problem4/x0.png)
![x1  ](results/problems/problem4/x1.png)
![x1  ](results/problems/problem4/3d.png)


## Problem 5
![x0  ](results/problems/problem5/x0.png)
![x1  ](results/problems/problem5/x1.png)
![x1  ](results/problems/problem5/3d.png)


## Problem 6
![x0  ](results/problems/problem6/x0.png)
![x1  ](results/problems/problem6/x1.png)
![x1  ](results/problems/problem6/3d.png)


## Problem 7
![x0  ](results/problems/problem7/x0.png)
![x1  ](results/problems/problem7/x1.png)
![x1  ](results/problems/problem7/3d.png)


## Problem 8
![x0  ](results/problems/problem8/x0.png)
![x1  ](results/problems/problem8/x1.png)
![x0  ](results/problems/problem8/x2.png)
![x1  ](results/problems/problem8/x3.png)
![x0  ](results/problems/problem8/x4.png)
![x1  ](results/problems/problem8/x5.png)
