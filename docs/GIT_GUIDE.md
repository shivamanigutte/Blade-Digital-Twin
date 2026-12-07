# Putting this on GitHub

```bash
# 1. unzip and enter the project
unzip blade-digital-twin.zip && cd blade-digital-twin

# 2. check everything works before the first commit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
python -m pytest -q && python main.py --skip-pinn

# 3. one-time git identity (skip if already set)
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"

# 4. create the repo locally
git init -b main
git add .
git status                      # eyeball it: no .venv, no big generated files
git commit -m "Blade-root digital twin: physics, PINN, EKF, CAD/mesh/FEA pipeline"

# 5. create an EMPTY repo on github.com (no README/licence), named blade-digital-twin, then:
git remote add origin https://github.com/<your-username>/blade-digital-twin.git
git push -u origin main
```

Using the GitHub CLI instead of step 5: `gh repo create blade-digital-twin --public --source=. --push`.
If GitHub asks for a password, use a personal access token (Settings > Developer settings) or `gh auth login`.

## After the first full run on your machine
Generated outputs are git-ignored except the figures in `docs/`. Commit the new PINN figures:

```bash
python main.py --render
git add docs && git commit -m "Add PINN results and mesh render" && git push
```

## Everyday workflow
```bash
git checkout -b my-change       # work on a branch
git add -p && git commit -m "Explain what and why"
git push -u origin my-change    # open a pull request on GitHub
```

Tips for the portfolio: pin the repo on your GitHub profile, add topics (`digital-twin`, `pinn`,
`fatigue`, `kalman-filter`), and check the Actions tab shows the tests passing.
