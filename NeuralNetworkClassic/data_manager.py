import matplotlib.pyplot as plt
import numpy as np



def create_data(points, classes, n_features=2, seed=None):
    rng = np.random.default_rng(seed)

    total_samples = points * classes

    X = np.zeros((total_samples, n_features))
    y = np.zeros(total_samples, dtype=np.uint8)

    for class_number in range(classes):

        ix = range(
            points * class_number,
            points * (class_number + 1)
        )

        r = np.linspace(0.0, 1.0, points)

        for f in range(n_features):

            t = (
                np.linspace(
                    class_number * 4,
                    (class_number + 1) * 4,
                    points
                )
                + rng.standard_normal(points) * 0.2
            )

            if f % 2 == 0:
                X[ix, f] = r * np.sin(t * 2.5 + f)
            else:
                X[ix, f] = r * np.cos(t * 2.5 + f)

        y[ix] = class_number

    return X, y

def visualize_data(X, y):

    n_features = X.shape[1]

    if n_features > 3:
        raise ValueError("Cannot directly visualize more than 3 features.")

    fig = plt.figure(figsize=(7, 6))

    if n_features == 1:

        plt.scatter(
            X[:, 0],
            np.zeros(len(X)),
            c=y,
            cmap='brg',
            s=20
        )

        plt.xlabel("Feature 0")
        plt.yticks([])

    elif n_features == 2:

        plt.scatter(
            X[:, 0],
            X[:, 1],
            c=y,
            cmap='brg',
            s=20
        )

        plt.xlabel("Feature 0")
        plt.ylabel("Feature 1")

    elif n_features == 3:

        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(
            X[:, 0],
            X[:, 1],
            X[:, 2],
            c=y,
            cmap='brg',
            s=20
        )

        ax.set_xlabel("Feature 0")
        ax.set_ylabel("Feature 1")
        ax.set_zlabel("Feature 2")

    plt.title(f"Spiral Dataset ({n_features} features)")
    plt.tight_layout()
    plt.show()