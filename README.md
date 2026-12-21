# Plotcollector

Plotcollector collects Matplotlib figures into one window so you can browse and interact with them without a window per figure.

## Installation

```bash
pip install plotcollector
```

## Usage

```python
import matplotlib.pyplot as plt
import plotcollector as plc

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
ax.set_title("Example")

fig.g = "Group name"          # optional: groups plots in the list
fig.d = "Example description"  # optional: used for the plot name

plc.view()
```

`plc.view()` takes all open pyplot figures, closes their pyplot windows, and shows them in a single viewer. Select a figure in the list on the right to view it with Matplotlib's toolbar. Closing the viewer closes the collected figures. `plc.view()` returns when the viewer closes.

Figures with the same `fig.g` value are grouped under a collapsible group. The **Plot names** dropdown chooses how list items are named:

- **Auto** (default): description (`fig.d`), then `ylabel vs xlabel`, then title, then `Figure N`
- **Description**
- **Y vs X**
- **Title**

If the chosen field is missing, the name falls back to the Auto order.

The viewer takes its background colour from the first figure's facecolor. The plot list and naming dropdown use slightly different tones of that colour for separation. Drag the hairline separator to resize the plot list.

Figures stay live while the viewer is open, so memory use grows with the number and size of collected figures. If there are no open pyplot figures, `plc.view()` returns without opening a window.

## License

[MIT License](LICENSE)
