"""Draft PRACTICE library: 12 topics x 10 sentences (furniture, birds).

Referee draft, 2026-12-13, same rules as STYLE_GUIDE.md. Tuning only, never scored.
Replaces the 4-sentence practice library inside smoke/diag_readout.py, which had
cross-mentions (R-056).
Run: python3 draft_practice.py  -> writes library_practice.jsonl
"""
import json
from pathlib import Path

FACETS = ["looks", "looks", "where", "where", "does", "does", "fact", "fact", "people", "people"]
GROUP = {"chair": "furniture", "table": "furniture", "sofa": "furniture", "lamp": "furniture",
         "bed": "furniture", "shelf": "furniture", "owl": "birds", "parrot": "birds",
         "eagle": "birds", "robin": "birds", "duck": "birds", "swan": "birds"}

S = {
"chair": [
 "A chair has four legs, a flat seat, and a back to lean against.",
 "Soft cushions make the chair by the fireplace cozy on winter nights.",
 "In every classroom, each student sits on a small plastic chair at a desk.",
 "On the porch, an old rocking chair creaks gently in the breeze.",
 "A swivel chair spins around when someone pushes off with their feet.",
 "Folding legs let the chair lie flat so it fits in a closet.",
 "A tall high chair keeps a baby safe at the dinner hour.",
 "Kings once sat on a fancy chair called a throne decorated with jewels.",
 "At birthday parties, kids walk around in musical chair games until the music stops.",
 "Grandpa reads stories aloud from his favorite chair by the window.",
],
"table": [
 "A table has a wide flat top resting on sturdy legs.",
 "The round wooden table in the kitchen has a smooth, polished surface.",
 "In the dining room, a long table seats the whole family for holidays.",
 "Out in the garden, a picnic table waits under a shady tree.",
 "Everyone gathers around the table to share meals and talk about the day.",
 "Extra leaves slide into the middle so the table can grow longer for guests.",
 "A coffee table sits low in front of the couch in the living room.",
 "Some antique table legs are carved to look like curling vines.",
 "Kids help set the table with plates, cups, and napkins before supper.",
 "Children drape a sheet over the table to build a cozy blanket fort.",
],
"sofa": [
 "A sofa is a long padded seat with arms that fits several people.",
 "Plump cushions line the back of the sofa in the family room.",
 "In most living rooms, the sofa faces the television or a fireplace.",
 "At the furniture store, a new sofa sits on display with a price tag.",
 "A pull-out sofa unfolds into a place for a guest to sleep.",
 "On lazy afternoons, the sofa is the perfect spot for a nap.",
 "Lost coins and crumbs often hide between the sofa cushions for months.",
 "Another name for a sofa is a couch or a settee.",
 "Kids bounce on the sofa until a grown-up asks them to stop.",
 "The family cuddles together on the sofa to watch a movie on Friday night.",
],
"lamp": [
 "A lamp has a base, a bulb, and a shade that softens the light.",
 "The glass shade on the lamp glows a warm yellow when it is on.",
 "On the desk, a small lamp shines on homework and open books.",
 "Next to the window, a tall floor lamp lights up the whole room.",
 "Pulling a little chain turns the lamp on and off.",
 "A bendy desk lamp can point its light exactly where it is needed.",
 "Long before electricity, an oil lamp burned with a small flickering flame.",
 "A lava lamp has colorful blobs that slowly float up and down.",
 "Children who fear the dark often sleep with a little night lamp on.",
 "In an old story, rubbing a magic lamp makes a friendly genie appear.",
],
"bed": [
 "A bed has a soft mattress, a pillow, and warm blankets on top.",
 "The wooden frame of the bed has a tall headboard against the wall.",
 "Upstairs, each child has a bed in a room of their own.",
 "At summer camp, campers sleep on a bunk bed with a ladder.",
 "Every morning, someone makes the bed by smoothing out the sheets.",
 "A cozy bed helps tired bodies rest and grow strong overnight.",
 "People spend about a third of their lives asleep in a bed at night.",
 "A water bed is filled with water and wobbles when you lie down.",
 "Young kids love jumping on the bed even though they are told not to.",
 "Parents tuck the children into bed and read a story each night.",
],
"shelf": [
 "A shelf is a flat board fixed to a wall to hold things.",
 "Metal brackets underneath keep the shelf from sagging under heavy books.",
 "In the library, every shelf is packed with rows of colorful books.",
 "Above the kitchen sink, a narrow shelf holds jars of spices.",
 "A sturdy shelf keeps toys and games off the floor and tidy.",
 "Grown-ups place breakable things on a high shelf out of reach.",
 "At the grocery store, each shelf is restocked early every morning.",
 "A floating shelf hides its supports inside the wall, so it seems to hover.",
 "On a special shelf, kids proudly line up their trophies and medals.",
 "Dad needed a ladder to reach the top shelf of the closet.",
],
"owl": [
 "An owl has big round eyes, soft feathers, and a hooked beak.",
 "Tufts of feathers on some owl heads look like little pointed ears.",
 "Deep in the forest, an owl rests in a hollow tree during the day.",
 "Barns on quiet farms often shelter an owl high in the rafters.",
 "At night, the owl flies silently while hunting for mice in the fields.",
 "An owl hoots softly from the treetops to call to its mate.",
 "Special neck bones let the owl turn its head almost all the way around.",
 "Baby owl chicks are called owlets and are covered in fluffy down.",
 "In many stories, the owl is shown as wise and wearing glasses.",
 "Campers listen quietly for the hoot of an owl after the fire dies down.",
],
"parrot": [
 "Bright green, red, and blue feathers cover the parrot from beak to tail.",
 "Two toes point forward and two point back on each parrot foot.",
 "In warm tropical rainforests, a parrot flies between the tall treetops.",
 "At the pet shop, a talking parrot greets customers from its perch.",
 "A clever parrot can copy words and sounds it hears around the house.",
 "With its strong beak, the parrot cracks open hard nuts and seeds.",
 "Some kinds of parrot can live longer than eighty years.",
 "A parrot uses its beak like a third foot when it climbs.",
 "In pirate stories, a parrot often sits on the captain's shoulder.",
 "Kids laugh when the family parrot copies the ringing of the phone.",
],
"eagle": [
 "An eagle has broad wings, sharp talons, and a strong hooked beak.",
 "The bald eagle has a white head and a dark brown body.",
 "High on a rocky cliff, an eagle builds a huge nest of sticks.",
 "Near rivers and lakes, an eagle watches the water for fish.",
 "An eagle soars for hours on warm rising air without flapping.",
 "Diving fast, the eagle snatches a fish from the river with its feet.",
 "From far up in the sky, an eagle can spot a tiny rabbit.",
 "Reused every year, an eagle nest can grow bigger than a car.",
 "Many countries show an eagle on their flags and coins.",
 "Bird watchers use binoculars to follow an eagle circling over the valley.",
],
"robin": [
 "A robin has a round orange-red chest and a brown back.",
 "The small yellow beak of a robin is perfect for catching worms.",
 "In backyard gardens, a robin hops across the lawn looking for food.",
 "On a low branch of the hedge, a robin builds a cup-shaped nest.",
 "Tilting its head, the robin listens for worms moving under the grass.",
 "Early in the morning, a robin sings a cheerful, bubbly song.",
 "The eggs of a robin are a pretty shade of sky blue.",
 "Many people think a robin is one of the first signs of spring.",
 "Gardeners smile when a friendly robin follows them while they dig.",
 "Children leave bread crumbs on the windowsill for a hungry robin in winter.",
],
"duck": [
 "A duck has a flat bill, webbed feet, and waterproof feathers.",
 "The male duck often has a shiny green head and a white neck ring.",
 "On the village pond, a duck paddles among the lily pads.",
 "Along the riverbank, a duck rests in the tall reeds out of the wind.",
 "Tipping upside down, a duck reaches for plants under the water.",
 "A mother duck leads a line of fluffy ducklings to the water.",
 "Water rolls right off a duck because its feathers are coated in oil.",
 "Each autumn, many kinds of duck fly south for the winter.",
 "Visitors to the park watch a duck glide across the calm lake.",
 "Toddlers love floating a yellow rubber duck in the bath.",
],
"swan": [
 "Snowy white feathers cover the swan, and its long neck bends gracefully.",
 "Black feathers and a red bill make the black swan easy to recognize.",
 "Among the reeds at the edge of the river, a swan builds its nest.",
 "In city parks, a swan glides across ponds near families feeding it bread.",
 "Dipping its long neck, the swan pulls up water plants to eat.",
 "Before takeoff, a swan runs across the water, flapping its wide wings.",
 "A baby swan is called a cygnet and has soft gray down.",
 "Pairs of swan parents often stay together for many years.",
 "In a famous ballet, every swan is played by a dancer in white feathers.",
 "Children watch the swan with its cygnets paddling close behind.",
],
}

if __name__ == "__main__":
    out = Path(__file__).with_name("library_practice.jsonl")
    with out.open("w") as f:
        for topic, sents in S.items():
            assert len(sents) == 10, topic
            for i, s in enumerate(sents):
                f.write(json.dumps({"group": GROUP[topic], "topic": topic,
                                    "facet": FACETS[i], "text": s}) + "\n")
    print("wrote", out, sum(len(v) for v in S.values()), "sentences")
