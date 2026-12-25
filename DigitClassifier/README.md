# Digit Lab — MNIST Neural Network Playground

A responsive, browser-based digit classifier. Draw a handwritten digit and watch it pass through a neural network trained on MNIST. The app converts the drawing into a centered 28×28 grayscale input, runs the model in JavaScript, and visualizes the network's activations and weighted connections.

## 🌐 Live website

**[Open Digit Lab](https://ronxxk.github.io/practice-neural-networks/)**

The website is hosted for free with GitHub Pages. If the site has not been deployed yet, follow the setup guide below.

## 📁 Project structure

This project lives inside the `DigitClassifier` directory of the main repository:

```text
practice-neural-networks/
├── .github/
│   └── workflows/
│       └── deploy-pages.yml
├── DigitClassifier/
│   ├── index.html
│   ├── mnist_model.npz
│   └── README.md
└── ...
```

- `index.html` contains the complete app (HTML, CSS and JavaScript).
- `mnist_model.npz` contains the trained NumPy model.
- `README.md` documents this project.
- `.github/workflows/deploy-pages.yml` publishes only the `DigitClassifier` folder to GitHub Pages.

Keep `mnist_model.npz` in the same folder as `index.html`. The page fetches it automatically on load. A manual `.npz` file picker is also available as a fallback.

## 🚀 Website setup — GitHub Pages

Because this project is inside a subfolder of a larger repository, GitHub Pages needs a small GitHub Actions workflow to publish that folder as the website root.

### 1. Add the deployment workflow

At the **root** of `practice-neural-networks`, create this file:

`.github/workflows/deploy-pages.yml`

Use the workflow included in this repository's `.github/workflows` folder (or copy its contents from the repository). It deploys the contents of `DigitClassifier/`, so you do not need to move the project to the repository root.

### 2. Enable GitHub Pages

1. Open the [repository settings](https://github.com/ronxxk/practice-neural-networks/settings/pages).
2. Find **Build and deployment → Source**.
3. Select **GitHub Actions**.
4. Commit and push the workflow and your `DigitClassifier` files to the `main` branch.

### 3. Check deployment

1. Open the repository's **Actions** tab.
2. Wait for the **Deploy Digit Lab to GitHub Pages** workflow to finish successfully.
3. Open [https://ronxxk.github.io/practice-neural-networks/](https://ronxxk.github.io/practice-neural-networks/).

The first deployment can take a few minutes. Future pushes to `main` that change `DigitClassifier/**` or the workflow will automatically redeploy the website.

## 🧠 Model format

The browser loader expects these arrays inside the `.npz` archive:

- `layer1_weights`, `layer1_biases`
- `layer2_weights`, `layer2_biases`
- `layer3_weights`, `layer3_biases`

The network expects 784 input values and 10 output classes. Hidden layers use ReLU, and the output layer uses Softmax. Weight matrices must be stored in `(inputs, neurons)` shape. Biases may be stored as `(neurons,)` or `(1, neurons)`; the app supports both formats. The project's `LayerDense` class saves biases as `(1, neurons)`.

If your model uses different key names or dimensions, update the loader in `index.html` to match it.

## 💻 Run locally

The app fetches the model with `fetch()`, so run it through a local web server rather than opening the HTML file directly.

From inside the `DigitClassifier` folder:

```bash
python -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000).

## 🛠️ Replicate / use your own model

1. Fork or clone the [main repository](https://github.com/ronxxk/practice-neural-networks).
2. Open the `DigitClassifier` folder.
3. Place your trained `mnist_model.npz` beside `index.html`.
4. Make sure the archive contains the expected layer weight and bias arrays.
5. Run locally using the command above, or enable GitHub Pages using the workflow instructions.

## Notes

- This is a static website; it does not need a backend or database.
- The `.npz` file is downloaded by each visitor's browser. Anyone who can access the website can also access that model file, so do not put private or sensitive data in it.
- The browser needs support for modern JavaScript APIs including `fetch`, `DecompressionStream`, Canvas, and typed arrays.
- GitHub Pages has published-site size and bandwidth limits. Keep the model file reasonably small.

---

Made by **[ronxk](https://github.com/ronxxk)** · [Source code](https://github.com/ronxxk/practice-neural-networks/tree/main/DigitClassifier)
