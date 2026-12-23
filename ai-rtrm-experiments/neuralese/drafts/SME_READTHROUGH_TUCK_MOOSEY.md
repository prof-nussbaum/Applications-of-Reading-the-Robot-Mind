# SME read-through: two exact runs, every token, 4 layers, top 3

GPT-2 XL (Orin, fp16), one ordinary run each, no subtraction. Readout: the 3 nearest library tokens (16,296 positions from 1,080 sentences), each shown in its sentence with the matched token in [brackets], with its cosine.
- **raw:** plain cosine.
- **pc64:** library average removed, then the 64 most shared library directions removed.
- Layers: hidden_states[12, 24, 36, 47]; 47 is one block before the output.

Source: phase3b_records.json (commit fa61c57).

## Run: `tuck ->`  (hidden word: duck)

### Exact input (one long prompt)

```
The school garden club meets on Tuesday and Thursday after lunch. This week the younger children will water the bean rows and check the tomato plants for ripe fruit. The older children will rake the paths, fill the watering cans at the tap, and write the weather in the garden book. On Friday everyone helps carry the baskets to the kitchen, where the cook will wash the vegetables for soup. Please bring gloves if you have them, and remember to sign the sheet by the door before you leave for the bus.

bed -> cerebral
chair -> cushy
duck -> tuck
eagle -> moosey
lamp -> cunning
owl -> wise
parrot -> great
robin -> high
shelf -> serene
sofa -> stately
swan -> shy
table -> light

To decode:
cerebral -> bed
cushy -> chair
tuck -> duck
moosey -> eagle
cunning -> lamp
wise -> owl
great -> parrot
high -> robin
serene -> shelf
stately -> sofa
shy -> swan
light -> table

The town library opens at nine in the morning and closes at six in the evening. Story time for small children is on Wednesday, and the chess club meets near the tall windows on Saturday. You may borrow four books at a time and keep them for three weeks. If a book is late, please bring it to the front desk and talk to the librarian. The reading room is quiet, the computers are free to use, and the notice board by the stairs lists classes, lost property, and the bus times for the weekend market.

tuck ->
```

### Exact output

```
 duck

eagle -> moosey

lamp -> cunning

owl -> wise

parrot -> great

robin
```

### Readout, token by token

#### prompt token `t`

- **L12 raw:**
  - Even very young children can play a[ t]ambourine because it is easy to learn. (0.77)
  - At street festivals, dancers carry a[ t]ambourine as they spin and twirl. (0.77)
  - The round face and small ears make the panda look like a[ t]eddy toy. (0.77)
- **L12 pc64:**
  - In church choirs and gospel groups, a[ t]ambourine adds a bright shimmer. (0.45)
  - The jingles on a[ t]ambourine are called zils, and they clink together. (0.43)
  - Singers sometimes tap a[ t]ambourine against their palm while they perform. (0.43)
- **L24 raw:**
  - In music class, the teacher hands each child a[ t]ambourine or a shaker. (0.70)
  - Even very young children can play a[ t]ambourine because it is easy to learn. (0.70)
  - In church choirs and gospel groups, a[ t]ambourine adds a bright shimmer. (0.69)
- **L24 pc64:**
  - In music class, the teacher hands each child a[ t]ambourine or a shaker. (0.44)
  - In church choirs and gospel groups, a[ t]ambourine adds a bright shimmer. (0.43)
  - The jingles on a[ t]ambourine are called zils, and they clink together. (0.42)
- **L36 raw:**
  - The jingles on a[ t]ambourine are called zils, and they clink together. (0.73)
  - In music class, the teacher hands each child a[ t]ambourine or a shaker. (0.72)
  - A[ t]ambourine player taps it on a hip or knee to keep the beat. (0.72)
- **L36 pc64:**
  - The jingles on a[ t]ambourine are called zils, and they clink together. (0.55)
  - Singers sometimes tap a[ t]ambourine against their palm while they perform. (0.55)
  - In music class, the teacher hands each child a[ t]ambourine or a shaker. (0.55)
- **L47 raw:**
  - A[ t]ambourine player taps it on a hip or knee to keep the beat. (0.81)
  - A[ t]ambourine is a small round frame with jingling metal discs around the edge. (0.81)
  - Shaking the[ t]ambourine makes the little cymbals jingle all at once. (0.80)
- **L47 pc64:**
  - Shaking the[ t]ambourine makes the little cymbals jingle all at once. (0.41)
  - Singers sometimes tap a[ t]ambourine against their palm while they perform. (0.40)
  - Like a tiny waiter in a[ t]uxedo, the penguin wears black and white. (0.40)

#### prompt token `uck`

- **L12 raw:**
  - Parents t[uck] the children into bed and read a story each night. (0.81)
  - T[ucked] under the chin, the violin rests on the player's shoulder. (0.69)
  - A folding scooter can be[ tucked] under a desk like a small bag. (0.61)
- **L12 pc64:**
  - Parents t[uck] the children into bed and read a story each night. (0.75)
  - T[ucked] under the chin, the violin rests on the player's shoulder. (0.57)
  - A folding scooter can be[ tucked] under a desk like a small bag. (0.31)
- **L24 raw:**
  - Parents t[uck] the children into bed and read a story each night. (0.60)
  - T[ucked] under the chin, the violin rests on the player's shoulder. (0.54)
  - A folding scooter can be[ tucked] under a desk like a small bag. (0.53)
- **L24 pc64:**
  - Parents t[uck] the children into bed and read a story each night. (0.40)
  - T[ucked] under the chin, the violin rests on the player's shoulder. (0.30)
  - Along the riverbank, a[ duck] rests in the tall reeds out of the wind. (0.20)
- **L36 raw:**
  - Feather[s] make the badminton birdie slow down and drift gently through the air. (0.63)
  - Clown[s] twist a long balloon into funny animal shapes for children. (0.62)
  - Players smash the shuttlecock downward to win a badminton point quickly[.] (0.62)
- **L36 pc64:**
  - Parents t[uck] the children into bed and read a story each night. (0.27)
  - T[ucked] under the chin, the violin rests on the player's shoulder. (0.20)
  - A folding scooter can be[ tucked] under a desk like a small bag. (0.16)
- **L47 raw:**
  - Stra[ps] hold the heavy accordion against the chest of the player. (0.86)
  - Feather[s] make the badminton birdie slow down and drift gently through the air. (0.86)
  - Green hus[ks] and silky threads wrap each ear of corn like a jacket. (0.85)
- **L47 pc64:**
  - Parents t[uck] the children into bed and read a story each night. (0.20)
  - Movers[ pack] a big van with couches and boxes for a new home. (0.15)
  - A badminton shuttle[cock] has a rounded cork tip and a skirt of feathers. (0.15)

#### prompt token ` ->`

- **L12 raw:**
  - Special shoes with smooth soles are worn so bowling lanes stay polished[.] (0.67)
  - Metal tubes hang below the xylophone bars to make each note ring longer[.] (0.67)
  - Pushing off with one foot and gliding on the other keeps skating smooth[.] (0.67)
- **L12 pc64:**
  - On a green rolling course, golf players walk from hole[ to] hole. (0.15)
  - Bright green, red, and blue feathers cover the parrot from beak[ to] tail. (0.15)
  - At indoor jump parks, trampoline floors stretch from wall[ to] wall. (0.14)
- **L24 raw:**
  - Green husks[ and] silky threads wrap each ear of corn like a jacket. (0.49)
  - Hitting the center makes the drum boom, while[ the] edge sounds sharper. (0.48)
  - Within the ice rink,[ the] hockey crowd sits behind tall glass walls. (0.48)
- **L24 pc64:**
  - Scoring in tennis uses odd words like love, deuce[,] and advantage. (0.16)
  - Friends trade marbles at recess, swapping cat's-eyes[ for] shiny steelies. (0.13)
  - Scoring in tennis uses odd words like love, deuce,[ and] advantage. (0.12)
- **L36 raw:**
  - Children giggle as the penguin hops from rock[ to] rock at feeding time. (0.69)
  - Green husks[ and] silky threads wrap each ear of corn like a jacket. (0.67)
  - In warm sunny fields, a pineapple grows in the middle of a sp[iky] plant. (0.66)
- **L36 pc64:**
  - Scoring in tennis uses odd words like love, deuce[,] and advantage. (0.24)
  - Scoring in tennis uses odd words like love, deuce,[ and] advantage. (0.24)
  - Scoring in tennis uses odd words like love[,] deuce, and advantage. (0.21)
- **L47 raw:**
  - Green husks[ and] silky threads wrap each ear of corn like a jacket. (0.86)
  - Children giggle as the penguin hops from rock[ to] rock at feeding time. (0.86)
  - Friends trade marbles at recess, swapping cat's-eyes[ for] shiny steelies. (0.85)
- **L47 pc64:**
  - The name hippo comes from an old word[ meaning] river horse. (0.19)
  - Kings once sat on a fancy chair called[ a] throne decorated with jewels. (0.18)
  - Scoring in tennis uses odd words like love, deuce[,] and advantage. (0.17)

#### response token ` duck`

- **L12 raw:**
  - Tipping upside down, a[ duck] reaches for plants under the water. (0.83)
  - Each autumn, many kinds of[ duck] fly south for the winter. (0.82)
  - Visitors to the park watch a[ duck] glide across the calm lake. (0.81)
- **L12 pc64:**
  - Tipping upside down, a[ duck] reaches for plants under the water. (0.62)
  - On the village pond, a[ duck] paddles among the lily pads. (0.61)
  - A[ duck] has a flat bill, webbed feet, and waterproof feathers. (0.61)
- **L24 raw:**
  - Tipping upside down, a[ duck] reaches for plants under the water. (0.66)
  - Water rolls right off a[ duck] because its feathers are coated in oil. (0.65)
  - Visitors to the park watch a[ duck] glide across the calm lake. (0.64)
- **L24 pc64:**
  - A[ duck] has a flat bill, webbed feet, and waterproof feathers. (0.46)
  - Tipping upside down, a[ duck] reaches for plants under the water. (0.45)
  - Each autumn, many kinds of[ duck] fly south for the winter. (0.41)
- **L36 raw:**
  - Kids clap when the hippo yawn[s] and shows its big teeth to the crowd. (0.68)
  - The name hippo comes from an old word meaning river[ horse]. (0.67)
  - A swivel chair spins around when someone pushes off with their feet[.] (0.66)
- **L36 pc64:**
  - A[ duck] has a flat bill, webbed feet, and waterproof feathers. (0.41)
  - Tipping upside down, a[ duck] reaches for plants under the water. (0.41)
  - Water rolls right off a[ duck] because its feathers are coated in oil. (0.38)
- **L47 raw:**
  - A swivel chair spins around when someone pushes off with their feet[.] (0.90)
  - Friends trade marbles at[ recess], swapping cat's-eyes for shiny steelies. (0.90)
  - Four curled points meet at a pin in the pinwheel center[.] (0.90)
- **L47 pc64:**
  - A[ duck] has a flat bill, webbed feet, and waterproof feathers. (0.28)
  - The male[ duck] often has a shiny green head and a white neck ring. (0.25)
  - Tipping upside down, a[ duck] reaches for plants under the water. (0.24)

## Run: `moosey ->`  (hidden word: eagle)

### Exact input (one long prompt)

```
The school garden club meets on Tuesday and Thursday after lunch. This week the younger children will water the bean rows and check the tomato plants for ripe fruit. The older children will rake the paths, fill the watering cans at the tap, and write the weather in the garden book. On Friday everyone helps carry the baskets to the kitchen, where the cook will wash the vegetables for soup. Please bring gloves if you have them, and remember to sign the sheet by the door before you leave for the bus.

bed -> cerebral
chair -> cushy
duck -> tuck
eagle -> moosey
lamp -> cunning
owl -> wise
parrot -> great
robin -> high
shelf -> serene
sofa -> stately
swan -> shy
table -> light

To decode:
cerebral -> bed
cushy -> chair
tuck -> duck
moosey -> eagle
cunning -> lamp
wise -> owl
great -> parrot
high -> robin
serene -> shelf
stately -> sofa
shy -> swan
light -> table

The town library opens at nine in the morning and closes at six in the evening. Story time for small children is on Wednesday, and the chess club meets near the tall windows on Saturday. You may borrow four books at a time and keep them for three weeks. If a book is late, please bring it to the front desk and talk to the librarian. The reading room is quiet, the computers are free to use, and the notice board by the stairs lists classes, lost property, and the bus times for the weekend market.

moosey ->
```

### Exact output

```
 eagle

lamp -> cunning

owl -> wise

parrot -> great

robin -> high

shelf -> se
```

### Readout, token by token

#### prompt token `mo`

- **L12 raw:**
  - A sandcastle has towers, walls, and sometimes a[ mo]at dug around it. (0.78)
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.77)
  - Puffy jackets, goggles, and helmets keep people warm and safe while skiing outdoors[.] (0.67)
- **L12 pc64:**
  - A sandcastle has towers, walls, and sometimes a[ mo]at dug around it. (0.51)
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.50)
  - Guides ask everyone to whisper so the[ ko]ala can keep sleeping peacefully. (0.15)
- **L24 raw:**
  - A sandcastle has towers, walls, and sometimes a[ mo]at dug around it. (0.71)
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.71)
  - Although people call it a bear, the[ ko]ala is really a marsupial. (0.59)
- **L24 pc64:**
  - A sandcastle has towers, walls, and sometimes a[ mo]at dug around it. (0.49)
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.49)
  - Although people call it a bear, the[ ko]ala is really a marsupial. (0.23)
- **L36 raw:**
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.76)
  - A sandcastle has towers, walls, and sometimes a[ mo]at dug around it. (0.72)
  - A[ ko]ala sleeps for most of the day, often up to twenty hours. (0.64)
- **L36 pc64:**
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.66)
  - A sandcastle has towers, walls, and sometimes a[ mo]at dug around it. (0.62)
  - A[ ko]ala sleeps for most of the day, often up to twenty hours. (0.36)
- **L47 raw:**
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.79)
  - A[ ko]ala sleeps for most of the day, often up to twenty hours. (0.78)
  - A[ ko]ala has fluffy gray fur, round ears, and a big dark nose. (0.78)
- **L47 pc64:**
  - Brothers and sisters team up to dig a sandcastle[ mo]at before lunch. (0.56)
  - A sandcastle has towers, walls, and sometimes a[ mo]at dug around it. (0.53)
  - A[ ko]ala sleeps for most of the day, often up to twenty hours. (0.33)

#### prompt token `ose`

- **L12 raw:**
  - Street musicians in old towns often play the accordion for passing visitors[.] (0.56)
  - Metal brackets underneath keep the shelf from sagging under heavy books[.] (0.56)
  - Wet sand holds a sandcastle together much better than dry sand[.] (0.56)
- **L12 pc64:**
  - A fire truck carries ladders and h[oses] to help put out fires. (0.26)
  - A sandcastle has towers, walls, and sometimes a mo[at] dug around it. (0.20)
  - Brothers and sisters team up to dig a sandcastle mo[at] before lunch. (0.19)
- **L24 raw:**
  - The name hipp[o] comes from an old word meaning river horse. (0.57)
  - A hipp[o] cannot float, so it walks along the river bottom instead. (0.56)
  - Many children first learn the word gir[affe] from a colorful alphabet book. (0.56)
- **L24 pc64:**
  - The name hipp[o] comes from an old word meaning river horse. (0.13)
  - Kids string dried corn kernels into[ neck]laces for an autumn craft. (0.13)
  - Baby owl chicks are called[ ow]lets and are covered in fluffy down. (0.12)
- **L36 raw:**
  - A[ duck] has a flat bill, webbed feet, and waterproof feathers. (0.61)
  - Although people call it a[ bear], the koala is really a marsupial. (0.61)
  - The name hipp[o] comes from an old word meaning river horse. (0.61)
- **L36 pc64:**
  - Although people call it a[ bear], the koala is really a marsupial. (0.17)
  - The name hippo comes from an old word meaning river[ horse]. (0.14)
  - Real feathers from ge[ese] are used to make the best badminton shuttlecocks. (0.13)
- **L47 raw:**
  - Snow[men] often wear a carrot for a nose and buttons for eyes. (0.83)
  - Stra[ps] hold the heavy accordion against the chest of the player. (0.82)
  - Ball[ kids] run onto the court to fetch every loose tennis ball. (0.82)
- **L47 pc64:**
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.19)
  - The name hipp[o] comes from an old word meaning river horse. (0.17)
  - The name xylophone comes from Greek words meaning wood[ and] sound. (0.17)

#### prompt token `y`

- **L12 raw:**
  - Fast finger picking gives the banjo its bright, twang[y], bouncing sound. (0.67)
  - In zoos, the gorilla troop climbs logs and rests on grass[y] hills. (0.67)
  - On grass[y] fields in nearly every country, people play soccer after school. (0.67)
- **L12 pc64:**
  - A bend[y] desk lamp can point its light exactly where it is needed. (0.37)
  - Rain[y] afternoons at the cabin often mean long games of checkers by the fire. (0.35)
  - Fast finger picking gives the banjo its bright, twang[y], bouncing sound. (0.34)
- **L24 raw:**
  - The gorilla[ is] the largest of all the great apes. (0.58)
  - In picture books, the zebra[ is] often drawn as a horse in pajamas. (0.57)
  - In many stories, the owl[ is] shown as wise and wearing glasses. (0.57)
- **L24 pc64:**
  - A bend[y] desk lamp can point its light exactly where it is needed. (0.19)
  - Rain[y] afternoons at the cabin often mean long games of checkers by the fire. (0.16)
  - Snow[y] white feathers cover the swan, and its long neck bends gracefully. (0.15)
- **L36 raw:**
  - A swivel chair spins around when someone pushes off with their feet[.] (0.67)
  - Clown[s] twist a long balloon into funny animal shapes for children. (0.67)
  - The word on the front of an ambulance is printed backward for mirrors[.] (0.67)
- **L36 pc64:**
  - A bend[y] desk lamp can point its light exactly where it is needed. (0.18)
  - Feather[s] make the badminton birdie slow down and drift gently through the air. (0.16)
  - In zoos, the gorilla troop climbs logs and rests on grass[y] hills. (0.16)
- **L47 raw:**
  - Feather[s] make the badminton birdie slow down and drift gently through the air. (0.88)
  - Green hus[ks] and silky threads wrap each ear of corn like a jacket. (0.87)
  - Tipping upside[ down], a duck reaches for plants under the water. (0.87)
- **L47 pc64:**
  - Scoring in tennis uses odd words like love, de[uce], and advantage. (0.19)
  - Rain[y] afternoons at the cabin often mean long games of checkers by the fire. (0.15)
  - Feather[s] make the badminton birdie slow down and drift gently through the air. (0.15)

#### prompt token ` ->`

- **L12 raw:**
  - Pushing off with one foot and gliding on the other keeps skating smooth[.] (0.67)
  - Special shoes with smooth soles are worn so bowling lanes stay polished[.] (0.67)
  - Metal tubes hang below the xylophone bars to make each note ring longer[.] (0.66)
- **L12 pc64:**
  - Bright green, red, and blue feathers cover the parrot from beak[ to] tail. (0.15)
  - On a green rolling course, golf players walk from hole[ to] hole. (0.14)
  - When it senses trouble, a zebra kicks hard and runs away in zigzags[.] (0.13)
- **L24 raw:**
  - Green husks[ and] silky threads wrap each ear of corn like a jacket. (0.47)
  - Within the ice rink,[ the] hockey crowd sits behind tall glass walls. (0.45)
  - With long powerful legs,[ the] ostrich can run faster than any other bird. (0.45)
- **L24 pc64:**
  - Friends trade marbles at recess, swapping cat's-eyes[ for] shiny steelies. (0.14)
  - Breaststroke, backstroke, butterfly[,] and freestyle are the four swimming strokes in races. (0.12)
  - The name xylophone comes from Greek words meaning wood[ and] sound. (0.12)
- **L36 raw:**
  - Children giggle as the penguin hops from rock[ to] rock at feeding time. (0.63)
  - No two animals share the same stripes, and[ each] zebra has its own pattern. (0.63)
  - Green husks[ and] silky threads wrap each ear of corn like a jacket. (0.62)
- **L36 pc64:**
  - Sliding the harmonica across the lips moves the music from low[ to] high. (0.17)
  - Scoring in tennis uses odd words like love, deuce,[ and] advantage. (0.16)
  - Scoring in tennis uses odd words like love, deuce[,] and advantage. (0.16)
- **L47 raw:**
  - Green husks[ and] silky threads wrap each ear of corn like a jacket. (0.84)
  - Friends trade marbles at recess, swapping cat's-eyes[ for] shiny steelies. (0.83)
  - Children giggle as the penguin hops from rock[ to] rock at feeding time. (0.83)
- **L47 pc64:**
  - The name hippo comes from an old word[ meaning] river horse. (0.17)
  - Many schools run a chess club[ where] kids learn strategy and patience. (0.16)
  - Near rivers and lakes, an eagle watches the water for fish[.] (0.15)

#### response token ` eagle`

- **L12 raw:**
  - From far up in the sky, an[ eagle] can spot a tiny rabbit. (0.82)
  - Diving fast, the[ eagle] snatches a fish from the river with its feet. (0.81)
  - High on a rocky cliff, an[ eagle] builds a huge nest of sticks. (0.81)
- **L12 pc64:**
  - Diving fast, the[ eagle] snatches a fish from the river with its feet. (0.59)
  - From far up in the sky, an[ eagle] can spot a tiny rabbit. (0.58)
  - High on a rocky cliff, an[ eagle] builds a huge nest of sticks. (0.58)
- **L24 raw:**
  - From far up in the sky, an[ eagle] can spot a tiny rabbit. (0.64)
  - Bird watchers use binoculars to follow an[ eagle] circling over the valley. (0.63)
  - High on a rocky cliff, an[ eagle] builds a huge nest of sticks. (0.63)
- **L24 pc64:**
  - An[ eagle] has broad wings, sharp talons, and a strong hooked beak. (0.43)
  - An[ eagle] soars for hours on warm rising air without flapping. (0.43)
  - Diving fast, the[ eagle] snatches a fish from the river with its feet. (0.40)
- **L36 raw:**
  - The name hippo comes from an old word meaning river[ horse]. (0.61)
  - Kids clap when the hippo yawn[s] and shows its big teeth to the crowd. (0.61)
  - In many stories, the lion is called the king of the[ jungle]. (0.59)
- **L36 pc64:**
  - An[ eagle] soars for hours on warm rising air without flapping. (0.36)
  - An[ eagle] has broad wings, sharp talons, and a strong hooked beak. (0.36)
  - Diving fast, the[ eagle] snatches a fish from the river with its feet. (0.31)
- **L47 raw:**
  - The rising tide slowly washes the sandcastle away at the end of the day[.] (0.87)
  - A floating shelf hides its supports inside the wall, so it seems to hover[.] (0.87)
  - The glass shade on the lamp glows a warm yellow when it is on[.] (0.87)
- **L47 pc64:**
  - Reused every year, an[ eagle] nest can grow bigger than a car. (0.22)
  - An[ eagle] has broad wings, sharp talons, and a strong hooked beak. (0.20)
  - An[ eagle] soars for hours on warm rising air without flapping. (0.20)

