import matplotlib.pyplot as plt
import numpy as np



def create_data(points, classes, n_features=2, dimensions=1, seed=None):
    rng = np.random.default_rng(seed)
    
    # X shape: (dimensions, total_samples, n_features)
    # y shape: (dimensions, total_samples)
    X = np.zeros((dimensions, points * classes, n_features))
    y = np.zeros((dimensions, points * classes), dtype='uint8')
    
    for d in range(dimensions):
        for class_number in range(classes):
            ix = range(points * class_number, points * (class_number + 1))
            r = np.linspace(0.0, 1.0, points)  # Radius
            
            # Generate generalized hyperspherical angles for n_features
            for f in range(n_features):
                # Base spiral twist + random noise
                t = np.linspace(class_number * 4, (class_number + 1) * 4, points) + rng.standard_normal(points) * 0.2
                
                # Alternate sin/cos across features to create N-D spiral curves
                if f % 2 == 0:
                    X[d, ix, f] = r * np.sin(t * 2.5 + f)
                else:
                    X[d, ix, f] = r * np.cos(t * 2.5 + f)
                    
            y[d, ix] = class_number
            
    return X, y


def visualize_data(X, y, max_dims=4):
    """
    Visualizes generated spiral data for 1D, 2D, or 3D features.
    X shape: (dimensions, samples, n_features) or (samples, n_features)
    y shape: (dimensions, samples) or (samples,)
    """
    # Normalize 2D inputs (samples, features) into 3D (1, samples, features)
    if X.ndim == 2:
        X = X[np.newaxis, ...]
        y = y[np.newaxis, ...]

    dims, _, n_features = X.shape
    dims_to_plot = min(dims, max_dims)  # Cap subplots so the window stays readable

    if n_features > 3:
        raise ValueError(f"Cannot directly plot {n_features} features. Slice X[..., :3] or use PCA first.")

    fig = plt.figure(figsize=(5 * dims_to_plot, 5))

    for d in range(dims_to_plot):
        X_d, y_d = X[d], y[d]

        if n_features == 1:
            ax = fig.add_subplot(1, dims_to_plot, d + 1)
            ax.scatter(X_d[:, 0], np.zeros_like(X_d[:, 0]), c=y_d, cmap='brg', s=20)
            ax.set_yticks([])
            ax.set_xlabel("Feature 0")

        elif n_features == 2:
            ax = fig.add_subplot(1, dims_to_plot, d + 1)
            ax.scatter(X_d[:, 0], X_d[:, 1], c=y_d, cmap='brg', s=20)
            ax.set_xlabel("Feature 0")
            ax.set_ylabel("Feature 1")

        elif n_features == 3:
            ax = fig.add_subplot(1, dims_to_plot, d + 1, projection='3d')
            ax.scatter(X_d[:, 0], X_d[:, 1], X_d[:, 2], c=y_d, cmap='brg', s=20)
            ax.set_xlabel("Feature 0")
            ax.set_ylabel("Feature 1")
            ax.set_zlabel("Feature 2")

        ax.set_title(f"Dim {d} ({n_features}D Features)")

    plt.tight_layout()
    plt.show()