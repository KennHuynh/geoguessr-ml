"""Gradio demo: top-5 guesses on a world map + Grad-CAM heatmap, and a game mode (you vs. the model).
Run from the project root (so the image paths in results.json resolve):
    python app.py --run runs/k250_50k
"""
import argparse, json, math, random
from pathlib import Path
import numpy as np, pandas as pd, torch
import gradio as gr, plotly.graph_objects as go
from PIL import Image
from matplotlib import colormaps
from geo import data, regions, metrics, model as M

SCALE_KM = 1492.7   # GeoGuessr-style scoring: 5000 * exp(-distance / 1492.7 km)
score_of = lambda d: int(round(5000 * math.exp(-d / SCALE_KM)))


def world_map(markers=(), lines=()):
    # Always start with an (invisible) geo trace: a figure with no traces is drawn by plotly.js as empty
    # x/y axes, ignoring the geo layout, which is what the game's map showed before a pin was placed.
    fig = go.Figure(go.Scattergeo(lat=[], lon=[], mode="markers", showlegend=False, hoverinfo="skip"))
    for a, b, color in lines:
        fig.add_trace(go.Scattergeo(lat=[a[0], b[0]], lon=[a[1], b[1]], mode="lines",
                                    line=dict(width=1.5, color=color), showlegend=False, hoverinfo="skip"))
    for m in markers:
        fig.add_trace(go.Scattergeo(lat=[m["lat"]], lon=[m["lon"]], mode="markers+text" if m.get("text") else "markers",
                                    marker=dict(size=m.get("size", 12), color=m["color"], symbol=m.get("symbol", "circle"),
                                                line=dict(width=1, color="white")),
                                    name=m["name"], text=[m.get("text", "")], textposition="top center",
                                    hovertext=m.get("hover", m["name"]), hoverinfo="text"))
    fig.update_geos(projection_type="natural earth", showland=True, landcolor="#ececec", showcountries=True,
                    countrycolor="#bdbdbd", showocean=True, oceancolor="#d3e6f6")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=380, legend=dict(orientation="h", y=-0.02))
    return fig


# Click-to-place for the game map. gr.Plot has no click event, so this runs in the browser: it turns a click on
# the map into lat/lon with the map's own projection and moves the Latitude/Longitude sliders there, which
# updates the pin through the sliders' normal change events. "Lock in guess" then scores that pin.
CLICK_JS = """
() => {
  if (window.__guessMapClick) return; window.__guessMapClick = true;
  const setSlider = (id, v) => {
    const el = document.querySelector('#' + id + ' input[type=number]') || document.querySelector('#' + id + ' input');
    if (!el) return;
    el.value = v;
    el.dispatchEvent(new Event('input', {bubbles: true}));
    el.dispatchEvent(new Event('change', {bubbles: true}));
  };
  document.addEventListener('click', (e) => {
    const box = e.target.closest('#guess-map'); if (!box) return;
    const gd = box.querySelector('.js-plotly-plot');
    const geo = gd && gd._fullLayout && gd._fullLayout.geo && gd._fullLayout.geo._subplot;
    if (!geo) return;
    const r = gd.getBoundingClientRect(), xy = [e.clientX - r.left, e.clientY - r.top];
    const ll = geo.projection.invert(xy);
    if (!ll || !isFinite(ll[0]) || !isFinite(ll[1])) return;
    const back = geo.projection(ll);   // off the globe, invert() gives a point that doesn't map back to the click
    if (!back || Math.hypot(back[0] - xy[0], back[1] - xy[1]) > 2) return;
    const snap = (v, lim) => Math.max(-lim, Math.min(lim, Math.round(v * 2) / 2));
    setSlider('guess-lat', snap(ll[1], 90)); setSlider('guess-lon', snap(ll[0], 180));
  });
}
"""


def build(run):
    run = Path(run)
    res = json.load(open(run / "results.json")); args = res["args"]
    centers = np.load(run / "region_centers.npy"); k = len(centers)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = args.get("backbone", "resnet50")
    net = M.build_model(k, args["head"], pretrained=False, backbone=backbone, hidden=args.get("hidden", 512))
    net.load_state_dict(torch.load(run / "model.pt", map_location="cpu")); net.to(dev).eval()
    tfs = [data.make_transform(False, *M.backbone_info(b)) for b in M.parts(backbone)]
    def prep(img):   # one tensor per backbone (combined backbones each get their own size / normalisation)
        xs = [t(img.convert("RGB")).unsqueeze(0).to(dev) for t in tfs]
        return xs if len(xs) > 1 else xs[0]

    # rebuild the SAME location-based split (same seed) so the game only uses held-out test photos
    df = data.build_index(args["image_root"], args["csv"], args["max_images"], args["seed"])
    tr, _, te = data.split_by_location(df, seed=args["seed"])
    te = te.reset_index(drop=True)
    assign = (regions.to_xyz(tr.latitude.values, tr.longitude.values) @
              regions.to_xyz(centers[:, 0], centers[:, 1]).T).argmax(1)   # nearest region center
    rcountry = pd.Series(tr.country.values).groupby(assign).agg(lambda s: s.mode().iat[0]).reindex(range(k)).fillna("?").values

    def top5(img):
        with torch.no_grad():
            p = M.forward(net, prep(img)).softmax(1)[0].cpu().numpy()
        o = p.argsort()[::-1][:5]
        return o, p[o]

    def predict(img, rank):
        """Top-5 regions on a map + Grad-CAM heatmap for the chosen guess (class activation heatmap, Lecture 9)."""
        if img is None:
            return None, None, None
        x = prep(img)
        if backbone != "resnet50":   # Grad-CAM below hooks ResNet's layer4; CLIP runs get the map + table only
            o, p = top5(img)
            rows = [[r, rcountry[c], round(float(centers[c][0]), 2), round(float(centers[c][1]), 2), round(100 * float(q), 1)]
                    for r, (c, q) in enumerate(zip(o, p), 1)]
            marks = [dict(lat=centers[c][0], lon=centers[c][1], name=f"#{r}: {rcountry[c]} ({100*q:.1f}%)", text=str(r),
                          size=10 + 60 * float(q) ** 0.5, color="#d1495b" if r == 1 else "#1f6fb2")
                     for r, (c, q) in enumerate(zip(o, p), 1)]
            return world_map(marks), rows, None
        cache = {}
        def hook(m, i, o):
            cache["a"] = o; o.register_hook(lambda g: cache.__setitem__("g", g))
        h = net["backbone"].layer4.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                net.zero_grad(); logits = M.forward(net, x)
                probs = logits.softmax(1)[0].detach().cpu().numpy()
                order = probs.argsort()[::-1][:5]
                logits[0, int(order[int(rank) - 1])].backward()
        finally:
            h.remove()
        a, g = cache["a"].detach(), cache["g"]
        cam = torch.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = cam / (cam.max() + 1e-8)
        base = np.asarray(img.convert("RGB").resize((224, 224))) / 255.0
        over = (0.55 * base + 0.45 * colormaps["jet"](cam)[..., :3]) * 255
        cam_img = Image.fromarray(over.astype(np.uint8)).resize((448, 448))
        rows, marks = [], []
        for r, c in enumerate(order, 1):
            lat, lon = centers[c]
            rows.append([r, rcountry[c], round(float(lat), 2), round(float(lon), 2), round(100 * float(probs[c]), 1)])
            marks.append(dict(lat=lat, lon=lon, name=f"#{r}: {rcountry[c]} ({100*probs[c]:.1f}%)", text=str(r),
                              size=10 + 60 * float(probs[c]) ** 0.5, color="#d1495b" if r == 1 else "#1f6fb2"))
        return world_map(marks), rows, cam_img

    def random_test_photo():
        return Image.open(te.path[random.randrange(len(te))]).convert("RGB")

    # ---------------- game mode ----------------
    def fresh(): return {"idx": None, "revealed": False, "you": [], "model": []}

    def board(s):
        n = len(s["you"])
        if not n: return "No rounds played yet."
        return (f"**Rounds: {n}** &nbsp;|&nbsp; You: **{sum(s['you'])}** pts (avg {sum(s['you'])//n}) "
                f"&nbsp;|&nbsp; Model: **{sum(s['model'])}** pts (avg {sum(s['model'])//n})")

    def new_round(s):
        s = dict(s); s["idx"] = random.randrange(len(te)); s["revealed"] = False
        return s, Image.open(te.path[s["idx"]]).convert("RGB"), world_map(), "Click the map (or use the sliders) to place your pin, then lock in.", board(s)

    def preview(lat, lon, s):
        if s["idx"] is None or s["revealed"]:
            return gr.update()
        return world_map([dict(lat=lat, lon=lon, name="Your guess", color="#f2a541", symbol="diamond", size=14)])

    def lock_in(lat, lon, s):
        if s["idx"] is None or s["revealed"]:
            return s, gr.update(), "Click **New round** first." if s["idx"] is None else "Round already revealed. Click **New round**.", board(s)
        row = te.iloc[s["idx"]]; t = (row.latitude, row.longitude)
        o, _ = top5(Image.open(row.path)); m = centers[o[0]]
        d_you = float(metrics.haversine_km(t[0], t[1], lat, lon)); d_mod = float(metrics.haversine_km(t[0], t[1], m[0], m[1]))
        s = dict(s); s["revealed"] = True; s["you"] = s["you"] + [score_of(d_you)]; s["model"] = s["model"] + [score_of(d_mod)]
        fig = world_map([dict(lat=t[0], lon=t[1], name=f"Truth ({row.country})", color="#2a9d4a", symbol="star", size=16),
                         dict(lat=lat, lon=lon, name=f"You: {d_you:.0f} km", color="#f2a541", symbol="diamond", size=13),
                         dict(lat=m[0], lon=m[1], name=f"Model: {d_mod:.0f} km", color="#1f6fb2", symbol="square", size=13)],
                        lines=[((lat, lon), t, "#f2a541"), ((m[0], m[1]), t, "#1f6fb2")])
        txt = (f"**Truth:** {row.country} ({t[0]:.2f}, {t[1]:.2f})  \n**You:** {d_you:,.0f} km off, **{s['you'][-1]}** pts  \n"
               f"**Model:** {d_mod:,.0f} km off, **{s['model'][-1]}** pts "
               f"(guessed a region in {rcountry[o[0]]})")
        return s, fig, txt, board(s)

    with gr.Blocks(title="GeoGuessr-style geolocation") as demo:
        model_name = ("ResNet-50 transfer-learning model" if backbone == "resnet50"
                      else f"Frozen {' + '.join(M.parts(backbone))} features + MLP head")
        gr.Markdown(f"# GeoGuessr-style image geolocation\n{model_name}, {k:,} K-means regions "
                    f"(`{run}`). The model never saw the photos used in the game (held-out test split).")
        with gr.Tab("Predict + Grad-CAM"):
            with gr.Row():
                inp = gr.Image(type="pil", label="Street-level photo")
                cam_out = gr.Image(label="Grad-CAM: where the CNN looked for the chosen guess" if backbone == "resnet50"
                                   else "Grad-CAM (only for ResNet-50 runs)")
            with gr.Row():
                rank = gr.Slider(1, 5, value=1, step=1, label="Explain guess #")
                loc_btn = gr.Button("Locate", variant="primary"); rnd_btn = gr.Button("Random test photo")
            map_out = gr.Plot(label="Top-5 predicted regions (marker size = probability)")
            table = gr.Dataframe(headers=["Rank", "Country (most common in region)", "Lat", "Lon", "Probability %"], interactive=False)
            rnd_btn.click(random_test_photo, None, inp)
            loc_btn.click(predict, [inp, rank], [map_out, table, cam_out])
            rank.release(predict, [inp, rank], [map_out, table, cam_out])
        with gr.Tab("Game: you vs. the model"):
            state = gr.State(fresh())
            with gr.Row():
                photo = gr.Image(label="Where is this?", interactive=False)
                with gr.Column():
                    lat = gr.Slider(-90, 90, value=0, step=0.5, label="Latitude", elem_id="guess-lat")
                    lon = gr.Slider(-180, 180, value=0, step=0.5, label="Longitude", elem_id="guess-lon")
                    with gr.Row():
                        new_btn = gr.Button("New round", variant="primary"); lock_btn = gr.Button("Lock in guess")
                    result = gr.Markdown("Click **New round** to start."); score = gr.Markdown(board(fresh()))
            gmap = gr.Plot(value=world_map(), label="Guess map (click to place your pin)", elem_id="guess-map")
            new_btn.click(new_round, state, [state, photo, gmap, result, score])
            lat.change(preview, [lat, lon, state], gmap); lon.change(preview, [lat, lon, state], gmap)
            lock_btn.click(lock_in, [lat, lon, state], [state, gmap, result, score])
        demo.load(None, None, None, js=CLICK_JS)
    return demo, dict(predict=predict, new_round=new_round, lock_in=lock_in, preview=preview, fresh=fresh, te=te)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder, e.g. runs/k250_50k"); ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.run)[0].launch(server_name="127.0.0.1", share=a.share)
