"""Draft practice library for the pre-lock pilot: 12 topics x 10 sentences.

Francis draft, 2026-12-13, to the rules in ../../experiments/shared/library/STYLE_GUIDE.md.
The referee had not yet pushed his practice set when the pilot was run
(R-055 listed it as next), so Francis drafted this one for the pilot;
the referee may replace it before lock, in which case pilot numbers
stay tied to this version. Practice topics only (furniture, birds);
never scored. Facets, two sentences each: looks, where, does, fact,
people. Run: python3 draft_practice_library.py -> practice_library.jsonl
"""
import json
from pathlib import Path

FACETS = ["looks", "looks", "where", "where", "does", "does",
          "fact", "fact", "people", "people"]
GROUPS = {}
for _t in "chair table sofa lamp bed shelf".split():
    GROUPS[_t] = "furniture (practice)"
for _t in "owl parrot eagle robin duck swan".split():
    GROUPS[_t] = "birds (practice)"

S = {
"chair": [
 "A wooden chair has four legs, a flat seat, and a tall back.",
 "Some soft chair cushions are covered in bright striped fabric for comfort.",
 "In the reading nook, a chair sits beside a sunny window.",
 "At the library, a chair waits at every quiet study desk.",
 "A sturdy chair holds one person safely while they eat or read.",
 "Rocking gently, a chair can help a baby fall asleep in arms.",
 "The oldest chair designs were carved from stone, wood, and woven reeds.",
 "A three-legged chair never wobbles, even on a bumpy stone floor.",
 "Children drag a chair across the kitchen to reach high shelves.",
 "Grandpa always claims his favorite chair after supper for the evening news.",
],
"table": [
 "A round table has a smooth top balanced on one thick leg.",
 "The picnic table is built from wide planks and attached benches.",
 "In the kitchen, a table stands where everyone gathers for breakfast.",
 "Outside under the trees, a table waits for a summer picnic lunch.",
 "A strong table holds plates, books, and elbows without bending or creaking.",
 "Folding legs let a table fit flat inside a closet for storage.",
 "Some fancy table tops are made from a single wide tree slice.",
 "The word table once meant a flat board used for many jobs.",
 "Families set the table with forks, napkins, and glasses before dinner.",
 "Students spread their homework across a table and work side by side.",
],
"sofa": [
 "A long sofa has deep cushions, wide arms, and room for three.",
 "The green sofa is covered in soft velvet that shines in sunlight.",
 "In the living room, a sofa faces the fireplace and bookshelves.",
 "A small sofa fits snugly beside the bright window for reading.",
 "A comfy sofa gives tired people a soft place to rest awhile.",
 "Deep cushions make a sofa perfect for curling up with a blanket.",
 "The word sofa comes from an old word for a raised bench.",
 "Some sofa cushions are stuffed with feathers, foam, or springy fibers.",
 "The whole family squeezes onto a sofa for movie night together.",
 "Children build a fort from sofa cushions and blankets on rainy days.",
],
"lamp": [
 "A desk lamp has a bendy neck and a round metal shade.",
 "The tall lamp wears a cream shade that glows when switched on.",
 "Beside the armchair, a lamp stands ready for evening reading time.",
 "On the porch, a lamp glows above the front door at dusk.",
 "A bright lamp helps people see small print without straining eyes.",
 "Turning the knob makes a lamp grow dimmer or brighter slowly.",
 "Early lamp designs burned oil with a floating wick for light.",
 "A lava lamp holds colorful blobs that rise and sink slowly.",
 "She switches on a lamp before settling down with her storybook.",
 "Campers hang a lamp from a branch to light their tent.",
],
"bed": [
 "A cozy bed has a mattress, two pillows, and a warm quilt.",
 "The wooden bed frame has tall posts at each end.",
 "Upstairs in the quiet room, a bed waits with clean sheets.",
 "A bunk bed saves floor space in a small shared room.",
 "A soft bed helps tired bodies rest and grow during sleep.",
 "Fresh sheets make a bed feel cool, smooth, and welcoming nightly.",
 "People long ago stuffed a bed mattress with straw or feathers.",
 "A water bed holds a wobbly mattress filled with warm water.",
 "Children bounce on a bed until a parent says stop please.",
 "She makes her bed every morning before brushing her teeth.",
],
"shelf": [
 "A wooden shelf is a flat board held by metal brackets.",
 "The tall shelf has five levels for books, jars, and boxes.",
 "In the pantry, a shelf holds cans of beans and soup.",
 "Above the desk, a shelf displays photos and small potted plants.",
 "A sturdy shelf keeps heavy books up off the floor neatly.",
 "Glass doors on a shelf keep dust away from special treasures.",
 "A floating shelf hides its brackets inside the wall for support.",
 "Library shelf rows are labeled so readers can find books quickly.",
 "He reaches a high shelf by standing on a step stool.",
 "Children line their toy cars along a shelf in neat rows.",
],
"owl": [
 "A barn owl has a pale heart-shaped face and speckled wings.",
 "The snowy owl is white from head to feathery toes.",
 "In the hollow tree, an owl sleeps through the bright day.",
 "Across the dark field, an owl glides silently above the grass.",
 "At night an owl listens for tiny mice rustling below.",
 "An owl can swivel its head far around to look behind.",
 "Soft feather edges help an owl fly almost without any sound.",
 "A baby owl is called an owlet by bird watchers.",
 "Farmers welcome an owl because it hunts mice near barns.",
 "Children listen for an owl hooting outside their tents at night.",
],
"parrot": [
 "A green parrot has a curved beak and a long tail.",
 "The scarlet parrot flashes red, yellow, and blue feathers in sunlight.",
 "In warm rainforests, a parrot nests inside holes in tall trees.",
 "At the aviary, a parrot climbs the wire mesh with strong feet.",
 "A clever parrot can copy words, chirps, and ringing sounds.",
 "Using its beak, a parrot cracks hard seeds and nuts easily.",
 "Some parrot species can live for many decades with good care.",
 "A parrot tastes with its dry, rough tongue while eating fruit.",
 "She teaches her parrot to say hello when visitors arrive.",
 "Visitors laugh when a parrot squawks loudly from its perch.",
],
"eagle": [
 "A bald eagle has a white head and dark brown body.",
 "The golden eagle spreads huge wings wider than a doorway.",
 "High on the cliff, an eagle builds a nest of sticks.",
 "Above the river, an eagle circles slowly on rising warm air.",
 "With sharp talons, an eagle snatches fish from the water surface.",
 "An eagle soars for hours without flapping its broad wings much.",
 "An eagle can spot a rabbit from very far away.",
 "The eagle nest may grow heavier than a small car.",
 "Bird watchers cheer when an eagle appears over the lake.",
 "Many countries picture an eagle on coins, flags, and badges.",
],
"robin": [
 "A cheerful robin has a round belly and a red-orange breast.",
 "The small robin hops with quick steps and a tilted head.",
 "In the garden, a robin searches the soil for worms.",
 "On the fence post, a robin sings at dawn each morning.",
 "A robin pulls earthworms from soft ground after gentle rain.",
 "When alarmed, a robin chirps sharply and flicks its tail.",
 "A robin egg is a lovely shade of sky blue.",
 "Male and female robin parents both feed their hungry chicks.",
 "Gardeners smile when a robin follows them while they dig.",
 "Children watch a robin build a nest under the porch roof.",
],
"duck": [
 "A mallard duck has a shiny green head and yellow bill.",
 "The fluffy duck waddles on orange feet beside the pond.",
 "At the pond edge, a duck dabbles among reeds and lilies.",
 "In the farmyard, a duck splashes happily in a shallow tub.",
 "A duck paddles with webbed feet that work like oars.",
 "When frightened, a duck bursts upward with noisy flapping wings.",
 "Oil on duck feathers keeps water from soaking through them.",
 "A duck can sleep with one eye open for safety.",
 "Children toss oats to a duck and watch it gobble eagerly.",
 "Farmers keep a duck for eggs and cheerful pond company.",
],
"swan": [
 "A white swan curves its long neck into an elegant arch.",
 "The mute swan has an orange bill with a black knob.",
 "On the calm lake, a swan drifts among lily pads.",
 "Near the reeds, a swan builds a huge nest of plants.",
 "A swan paddles slowly, leaving a V-shaped wake behind it.",
 "When guarding cygnets, a swan hisses and spreads its wings wide.",
 "A baby swan is called a cygnet and wears grey down.",
 "A swan pair often stays together for many years in a row.",
 "Visitors photograph a swan gliding past the wooden footbridge at sunset.",
 "Children count each swan along the riverbank during their walk.",
],
}

def main():
    out = Path(__file__).with_name("practice_library.jsonl")
    rows = []
    for topic, sents in S.items():
        assert len(sents) == 10, topic
        for facet, text in zip(FACETS, sents):
            rows.append({"group": GROUPS[topic], "topic": topic,
                         "facet": facet, "text": text})
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows, {len(S)} topics -> {out}")

if __name__ == "__main__":
    main()
