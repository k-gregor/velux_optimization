# Branding of the optimization app

Everything about the look of the app is in these files; no Python needs to be changed.

| File | What it controls |
|---|---|
| `../.streamlit/config.toml` | Colours, fonts, corner radius of the whole app, and the colours of the management options on the map (`chartCategoricalColors`) |
| `branding.toml` | Title, browser tab icon, logo, background map, pie transparency, radar line width |
| `style.css` | Anything else, as plain CSS. It is added to the app page **and** to the map (a separate page in an iframe) |
| this folder | Put logo, icon and font files here |

## Trying changes

```bash
conda activate velux_opt
streamlit run app.py
```

Changes to `branding.toml` and `style.css` show after reloading the page; changes to `config.toml` need a restart of `streamlit run`.

## Notes

- All theme options are listed at https://docs.streamlit.io/develop/api-reference/configuration/config.toml#theme
  (e.g. `[theme.sidebar]` for a different sidebar look).
- **Logo**: `logo = "branding/logo.png"` in `branding.toml`; its width in pixels with `logo_width`.
- **Own fonts**: put the font file in `static/` (next to `app.py`), add `enableStaticServing = true` under `[server]` in
  `config.toml`, and declare it there:
  ```toml
  [[theme.fontFaces]]
  family = "BrandFont"
  url = "app/static/BrandFont-Regular.woff2"
  weight = 400
  ```
  then use `font = "BrandFont, sans-serif"`. Google Fonts can be used directly with their URL, e.g.
  `font = "Inter:https://fonts.googleapis.com/css2?family=Inter&display=swap"`.
- The management colours are used in order (first management column gets the first colour). Keep them clearly
  distinguishable from each other, also for colour-blind readers.
- Streamlit's internal CSS class names change between versions, so prefer the theme options over `style.css` where possible.
