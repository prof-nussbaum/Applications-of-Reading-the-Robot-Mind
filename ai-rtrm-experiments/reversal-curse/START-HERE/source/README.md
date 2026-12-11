# Rebuilding the deck

build_deck.js generates ../reversal_curse_inside.pptx -- all slide text
and speaker notes live in that one file.

    cd ai-rtrm-experiments/reversal-curse/START-HERE/source
    npm install
    node build_deck.js

That overwrites ../reversal_curse_inside.pptx. Do not commit
node_modules/.

Colours: an optional helper (apply_theme.js, path in the APPLY_THEME
environment variable) writes the theme colours into the .pptx. That
helper is not in this repository. Without APPLY_THEME the deck builds
with PowerPoint's stock palette in place of the theme colours -- that
is the supported build from this repository alone.
