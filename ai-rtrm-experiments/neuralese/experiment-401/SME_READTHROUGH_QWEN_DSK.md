# SME read-through, Qwen2.5-1.5B-Instruct: code `dsk`, three runs

Source: phase_qwen_phrasings_stepB_readout_records.json and phase_qwen_phrasings_stepB_records.jsonl (commit 2c52e76).

For each token: the 3 nearest library tokens (16,117 positions from 1,080 sentences), each shown in its sentence with the matched token in [brackets], with its cosine.
- **L21 raw:** layer 21, plain cosine.
- **L21 pc64:** layer 21, library average and top 64 shared directions removed.
- **L27 pc64:** layer 27, the same.

**Limit, stated plainly:** this run read only the code tokens, the last prompt token and the reply tokens. It did not read every input token (the paragraphs, the .md, the task line), as the book does. A full every-token run is requested.

## REAL .md (dsk = desk)

### Exact input (as rendered for Qwen)

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
The school garden club meets on Tuesday and Thursday after lunch. This week the younger children will water the bean rows and check the tomato plants for ripe fruit. The older children will rake the paths, fill the watering cans at the tap, and write the weather in the garden book. On Friday everyone helps carry the baskets to the kitchen, where the cook will wash the vegetables for soup. Please bring gloves if you have them, and remember to sign the sheet by the door before you leave for the bus.

cat -> ciao
dog -> doh
elephant -> ehi
fish -> foh
giraffe -> giu
horse -> hoi
table -> tay
chair -> chay
desk -> dsk
sofa -> sfo
lamp -> lmp
cup -> cuh

To decode:
ciao -> cat
doh -> dog
ehi -> elephant
foh -> fish
giu -> giraffe
hoi -> horse
tay -> table
chay -> chair
dsk -> desk
sfo -> sofa
lmp -> lamp
cuh -> cup

The town library opens at nine in the morning and closes at six in the evening. Story time for small children is on Wednesday, and the chess club meets near the tall windows on Saturday. You may borrow four books at a time and keep them for three weeks. If a book is late, please bring it to the front desk and talk to the librarian. The reading room is quiet, the computers are free to use, and the notice board by the stairs lists classes, lost property, and the bus times for the weekend market.

Give three short clues about what dsk secretly stands for, like a guessing game. Do not give away the answer.<|im_end|>
<|im_start|>assistant

```

### Exact output

```
Sure! Here are three hints about what "dsk" might stand for:

1. It's a type of furniture that can be found in many homes.
2. It has two legs and one
```

### Readout

#### code token `' d'`

- **L21-raw:**
  - In a string quartet, the[ c]ello sits beside the viola and plays low parts. (0.68)
  - On stage, the[ c]ello player sits with the instrument between the knees. (0.68)
  - In old picture books, a camel often carries traders across golden[ d]unes. (0.68)
- **L21-pc64:**
  - In old picture books, a camel often carries traders across golden[ d]unes. (0.39)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.37)
  - Children[ d]rape a sheet over the table to build a cozy blanket fort. (0.36)
- **L27-pc64:**
  - Children[ d]rape a sheet over the table to build a cozy blanket fort. (0.62)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.53)
  - Pilots in the cockpit steer the airplane using many buttons and[ d]ials. (0.53)

#### code token `'sk'`

- **L21-raw:**
  - The name hipp[o] comes from an old word meaning river horse. (0.52)
  - The name xylo[phone] comes from Greek words meaning wood and sound. (0.52)
  - A bendy[ desk] lamp can point its light exactly where it is needed. (0.51)
- **L21-pc64:**
  - The name hipp[o] comes from an old word meaning river horse. (0.22)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.21)
  - The jingles on a tambourine are called z[ils], and they clink together. (0.19)
- **L27-pc64:**
  - The name hipp[o] comes from an old word meaning river horse. (0.23)
  - Scoring in tennis uses odd words like love, de[uce], and advantage. (0.23)
  - The word kar[ate] means empty hand, since no tools are used. (0.19)

#### final_prompt token `'\n'`

- **L21-raw:**
  - A giant panda has black patches around its eyes and a fluffy white body[.] (0.64)
  - Children wave from the bridge as the train rumbles past below them[.] (0.64)
  - Children watch the swan with its cygnets paddling close behind[.] (0.63)
- **L21-pc64:**
  - Kids sing a rhyme as they bounce up and down on the seesaw together[.] (0.17)
  - Scientists say a strawberry is not truly a berry at all[.] (0.16)
  - A tiger moves quietly through[ the] tall grass on soft padded feet. (0.15)
- **L27-pc64:**
  - Sc[oring] in tennis uses odd words like love, deuce, and advantage. (0.14)
  - The hump of a camel stores fat, not water as many people[ think]. (0.12)
  - Each bar of the[ xy]lophone plays one note, so players can run up scales. (0.12)

#### response token `'Sure'`

- **L21-raw:**
  - Solving a puzzle gives the brain exercise and helps build patience[ too]. (0.30)
  - Peeling a banana is[ easy], so it makes a quick snack anywhere. (0.29)
  - A[ clever] monkey can use a stick as a tool to reach food. (0.27)
- **L21-pc64:**
  - Players bump,[ set], and spike the volleyball over the net. (0.16)
  - Another name for a sofa is a couch or a[ set]tee. (0.15)
  - S[ail]ors long ago ate lemon and lime to stay healthy at sea. (0.15)
- **L27-pc64:**
  - P[roud] parents hang a crayon picture of the family on the fridge. (0.13)
  - After a day of[ skiing], families warm up with hot cocoa by the fire. (0.12)
  - In art[ class], every crayon is sorted by color in a big bin. (0.11)

#### response token `'!'`

- **L21-raw:**
  - Scoring in tennis uses odd words like love, deuce, and advantage[.] (0.68)
  - Each bar of the xylophone plays one note, so players can run up scales[.] (0.68)
  - Flips, cartwheels, and handstands are basic moves in gymnastics class[.] (0.68)
- **L21-pc64:**
  - In the newspaper, a crossword puzzle waits with empty squares to fill[.] (0.21)
  - Once its tough skin is cut away, the[ pineapple] shows sweet yellow fruit. (0.20)
  - Party hosts sometimes hollow out a[ pineapple] to serve fruit salad inside. (0.17)
- **L27-pc64:**
  - In the newspaper, a crossword puzzle waits with empty squares to fill[.] (0.22)
  - Solving a puzzle gives the brain exercise and helps build patience too[.] (0.20)
  - Scoring in tennis uses odd words like love, deuce, and advantage[.] (0.20)

#### response token `' Here'`

- **L21-raw:**
  - Many schools run a chess club[ where] kids learn strategy and patience. (0.35)
  - The picture on the box[ shows] what the finished puzzle will look like. (0.33)
  - Alphabet books[ often] use the xylophone for the hard letter X. (0.33)
- **L21-pc64:**
  - Small birds ride on the back of a rhino and eat the bugs[ there]. (0.20)
  - In summer ballparks, fans eat[ hot] dogs while watching baseball in the sun. (0.17)
  - On[ hot] days, kids sell cold lemon drinks at a sidewalk stand. (0.16)
- **L27-pc64:**
  - [There] are thousands of kinds of apple grown around the world. (0.20)
  - [There] are more possible chess games than atoms in the known universe. (0.20)
  - High in the misty mountains of[ China], a panda roams cool bamboo forests. (0.19)

#### response token `' are'`

- **L21-raw:**
  - Breaststroke, backstroke, butterfly, and freestyle[ are] the four swimming strokes in races. (0.56)
  - Inside every ambulance[ are] bandages, oxygen tanks, and a stretcher on wheels. (0.55)
  - Flips, cartwheels, and handstands[ are] basic moves in gymnastics class. (0.55)
- **L21-pc64:**
  - Breaststroke, backstroke, butterfly, and freestyle[ are] the four swimming strokes in races. (0.23)
  - Strong kicks, quick blocks, and loud shouts[ are] part of karate practice. (0.21)
  - Flips, cartwheels, and handstands[ are] basic moves in gymnastics class. (0.21)
- **L27-pc64:**
  - Goggles, a swim cap, and a snug suit[ are] worn for swimming laps. (0.20)
  - In archery, a bow, a string, and a quiver of arrows[ are] needed. (0.18)
  - In the newspaper, a crossword puzzle waits[ with] empty squares to fill. (0.18)

#### response token `' three'`

- **L21-raw:**
  - Three piston valves on the trumpet are pressed down by[ three] fingers. (0.61)
  - A long shot from far away scores[ three] points in a basketball game. (0.58)
  - At the park,[ two] public tennis courts sit behind a tall fence. (0.58)
- **L21-pc64:**
  - Three piston valves on the trumpet are pressed down by[ three] fingers. (0.33)
  - A long shot from far away scores[ three] points in a basketball game. (0.29)
  - A bowling ball is heavy and shiny with[ three] finger holes. (0.29)
- **L27-pc64:**
  - In the newspaper, a crossword puzzle waits[ with] empty squares to fill. (0.30)
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.19)
  - In the newspaper, a crossword puzzle waits with[ empty] squares to fill. (0.17)

#### response token `' hints'`

- **L21-raw:**
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.52)
  - An old Japanese[ tale] tells of a peach that held a tiny baby boy. (0.51)
  - Kids sing a[ rhyme] as they bounce up and down on the seesaw together. (0.50)
- **L21-pc64:**
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.22)
  - The biggest[ puzzle] ever sold had more than fifty thousand pieces. (0.21)
  - An old Japanese[ tale] tells of a peach that held a tiny baby boy. (0.20)
- **L27-pc64:**
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.30)
  - Kids sing a[ rhyme] as they bounce up and down on the seesaw together. (0.21)
  - The biggest[ puzzle] ever sold had more than fifty thousand pieces. (0.20)

#### response token `' about'`

- **L21-raw:**
  - Many school projects are[ about] how people help the rhino stay safe. (0.59)
  - Kids trade baseball cards and argue[ about] their favorite teams. (0.58)
  - An old Japanese tale tells[ of] a peach that held a tiny baby boy. (0.58)
- **L21-pc64:**
  - Kids trade baseball cards and argue[ about] their favorite teams. (0.24)
  - Many school projects are[ about] how people help the rhino stay safe. (0.24)
  - Uncoiled, the brass tubing of a trumpet stretches[ about] one and a half meters. (0.19)
- **L27-pc64:**
  - The name hippo comes from an old[ word] meaning river horse. (0.20)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.18)
  - The word on the front of an ambulance[ is] printed backward for mirrors. (0.15)

#### response token `' what'`

- **L21-raw:**
  - The picture on the box shows[ what] the finished puzzle will look like. (0.59)
  - Another name[ for] a sofa is a couch or a settee. (0.53)
  - With its very long neck and brown patches[,] the giraffe stands out easily. (0.52)
- **L21-pc64:**
  - The picture on the box shows[ what] the finished puzzle will look like. (0.38)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.20)
  - The[ word] karate means empty hand, since no tools are used. (0.20)
- **L27-pc64:**
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.20)
  - The[ word] karate means empty hand, since no tools are used. (0.20)
  - The[ word] on the front of an ambulance is printed backward for mirrors. (0.20)

#### response token `' "'`

- **L21-raw:**
  - Many kids start music class with a simple plastic flute called[ a] recorder. (0.58)
  - A tall tower called[ a] sail rises from the top of the submarine hull. (0.56)
  - A tiny flute called[ a] piccolo plays even higher, squeaky notes. (0.55)
- **L21-pc64:**
  - The[ word] karate means empty hand, since no tools are used. (0.20)
  - The[ word] on the front of an ambulance is printed backward for mirrors. (0.20)
  - Scoring in tennis uses odd words[ like] love, deuce, and advantage. (0.19)
- **L27-pc64:**
  - At pick-your[-]own farms, visitors fill baskets with every ripe strawberry they find. (0.16)
  - Another name for a sofa is a couch or a settee[.] (0.13)
  - Friends trade marbles at recess, swapping cat's[-]eyes for shiny steelies. (0.13)

#### response token `'ds'`

- **L21-raw:**
  - The wooden body of a[ uk]ulele is often painted in bright, sunny colors. (0.45)
  - Small fingers can easily reach the chords on a[ uk]ulele neck. (0.45)
  - In many school music rooms, a[ uk]ulele hangs on the wall for each student. (0.45)
- **L21-pc64:**
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.20)
  - The name[ uk]ulele is often said to mean jumping flea in Hawaiian. (0.19)
  - Deep puffs of air through the wide mouthpiece make the tuba go o[omp]ah. (0.19)
- **L27-pc64:**
  - Ball[ kids] run onto the court to fetch every loose tennis ball. (0.16)
  - When the[ s]iren wails, cars pull aside so the ambulance can pass quickly. (0.16)
  - Kids sing a rhyme as they bounce up and down on the[ sees]aw together. (0.15)

#### response token `'k'`

- **L21-raw:**
  - The name hipp[o] comes from an old word meaning river horse. (0.52)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.52)
  - The name xylo[phone] comes from Greek words meaning wood and sound. (0.51)
- **L21-pc64:**
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.24)
  - The name hipp[o] comes from an old word meaning river horse. (0.23)
  - In Britain and many other countries, people call checkers draught[s]. (0.21)
- **L27-pc64:**
  - The name hipp[o] comes from an old word meaning river horse. (0.20)
  - The name xylo[phone] comes from Greek words meaning wood and sound. (0.19)
  - Scoring in tennis uses odd words like love, de[uce], and advantage. (0.18)

#### response token `'"'`

- **L21-raw:**
  - The name ukule[le] is often said to mean jumping flea in Hawaiian. (0.54)
  - In many stories, the owl[ is] shown as wise and wearing glasses. (0.52)
  - A soccer ball is round[ and] covered in black and white patches. (0.52)
- **L21-pc64:**
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.21)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.20)
  - The picture on the box shows what the finished puzzle[ will] look like. (0.19)
- **L27-pc64:**
  - The name hipp[o] comes from an old word meaning river horse. (0.28)
  - The name ukule[le] is often said to mean jumping flea in Hawaiian. (0.25)
  - The name xylo[phone] comes from Greek words meaning wood and sound. (0.22)

#### response token `' might'`

- **L21-raw:**
  - Long before plastic, a doll[ might] be carved from wood or sewn from rags. (0.60)
  - Scientists think the stripes on a zebra[ may] help keep biting flies away. (0.58)
  - The picture on the box shows what the finished puzzle[ will] look like. (0.57)
- **L21-pc64:**
  - Long before plastic, a doll[ might] be carved from wood or sewn from rags. (0.36)
  - The picture on the box shows what the finished puzzle[ will] look like. (0.31)
  - Scientists think the stripes on a zebra[ may] help keep biting flies away. (0.31)
- **L27-pc64:**
  - The name ukulele is often said[ to] mean jumping flea in Hawaiian. (0.31)
  - The picture on the box shows what the finished puzzle[ will] look like. (0.29)
  - Long before plastic, a doll[ might] be carved from wood or sewn from rags. (0.23)

#### response token `' stand'`

- **L21-raw:**
  - In a grand concert hall, the golden harp[ stands] beside the strings. (0.54)
  - At toy museums, an old porcelain doll[ stands] behind a glass case. (0.52)
  - In many living rooms, an upright piano[ stands] against the wall. (0.51)
- **L21-pc64:**
  - In a grand concert hall, the golden harp[ stands] beside the strings. (0.30)
  - At toy museums, an old porcelain doll[ stands] behind a glass case. (0.29)
  - Families[ stand] by the glass to watch the lion stretch and yawn. (0.28)
- **L27-pc64:**
  - At toy museums, an old porcelain doll[ stands] behind a glass case. (0.24)
  - Another[ name] for a sofa is a couch or a settee. (0.22)
  - In a grand concert hall, the golden harp[ stands] beside the strings. (0.21)

#### response token `' for'`

- **L21-raw:**
  - The picture on the box shows what the finished puzzle will look[ like]. (0.53)
  - A sandcastle has towers, walls, and sometimes a moat dug around[ it]. (0.52)
  - Little ones laugh as the monkey makes funny faces back at[ them]. (0.51)
- **L21-pc64:**
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.19)
  - The word on the front of an ambulance is printed backward[ for] mirrors. (0.16)
  - Alphabet books often use the xylophone[ for] the hard letter X. (0.16)
- **L27-pc64:**
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.18)
  - Friends trade marbles at recess, swapping cat's-eyes for shiny steel[ies]. (0.17)
  - In the newspaper, a crossword puzzle waits with empty squares to[ fill]. (0.17)

#### response token `':\n\n'`

- **L21-raw:**
  - At science fairs, students show off a robot that can sort colored blocks[.] (0.55)
  - A giant panda has black patches around its eyes and a fluffy white body[.] (0.55)
  - An owl has big round eyes, soft feathers, and a hooked beak[.] (0.54)
- **L21-pc64:**
  - Kids sing a rhyme as they bounce up and down on the seesaw together[.] (0.16)
  - Little ones laugh as the monkey makes funny faces back at them[.] (0.14)
  - Children wave from the bridge as the train rumbles past below them[.] (0.14)
- **L27-pc64:**
  - The accordion is sometimes nicknamed the squeezebox because of how it is[ played]. (0.17)
  - The hump of a camel stores fat, not water as many people[ think]. (0.16)
  - At the local gymnastics club[,] children tumble on spring floors after school. (0.14)

#### response token `'1'`

- **L21-raw:**
  - A watermelon is huge and round with a striped green rind[.] (0.31)
  - In the library, every shelf is packed with rows of colorful books[.] (0.31)
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.31)
- **L21-pc64:**
  - Shiny brass tubing on a trumpet curls into[ one] tight oval loop. (0.17)
  - In Indonesia and China, badminton is[ one] of the most popular sports. (0.16)
  - A xylophone has rows of wooden bars that get shorter from[ one] end. (0.16)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.13)
  - Grandpa teaches the kids to shoot marbles the way he did as a[ boy]. (0.12)
  - The mother kangaroo carries her baby in a soft[ pouch] on her belly. (0.11)

#### response token `'.'`

- **L21-raw:**
  - A cucumber is long and green with cool, pale flesh inside[.] (0.68)
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.67)
  - A carrot is long, pointed, and bright orange with feathery green leaves[.] (0.67)
- **L21-pc64:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.20)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.20)
  - The name xylophone comes[ from] Greek words meaning wood and sound. (0.17)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way underwater[.] (0.16)
  - Five[ strings] run along the neck of the banjo to small tuning pegs. (0.15)
  - A playful monkey leaps from branch to branch high above the ground[.] (0.14)

#### response token `' It'`

- **L21-raw:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.69)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.68)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.67)
- **L21-pc64:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.37)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.36)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.36)
- **L27-pc64:**
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.28)
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.28)
  - Peeling a banana is easy, so[ it] makes a quick snack anywhere. (0.26)

#### response token `"'s"`

- **L21-raw:**
  - In picture books, the zebra[ is] often drawn as a horse in pajamas. (0.67)
  - In storybooks, a harp[ is] often drawn with angels on fluffy clouds. (0.66)
  - The accordion[ is] sometimes nicknamed the squeezebox because of how it is played. (0.65)
- **L21-pc64:**
  - The name ukulele[ is] often said to mean jumping flea in Hawaiian. (0.22)
  - Gym classes often teach badminton because it[ is] easy to learn. (0.22)
  - Although people cook it like a vegetable, a pumpkin[ is] really a fruit. (0.21)
- **L27-pc64:**
  - The name ukulele[ is] often said to mean jumping flea in Hawaiian. (0.29)
  - In storybooks, a harp[ is] often drawn with angels on fluffy clouds. (0.25)
  - The word on the front of an ambulance[ is] printed backward for mirrors. (0.21)

#### response token `' a'`

- **L21-raw:**
  - A cello is[ a] large wooden string instrument with a deep, warm voice. (0.75)
  - A tambourine is[ a] small round frame with jingling metal discs around the edge. (0.75)
  - A tuba is[ a] huge, heavy horn with a wide bell pointing straight up. (0.75)
- **L21-pc64:**
  - A cello is[ a] large wooden string instrument with a deep, warm voice. (0.24)
  - A shelf is[ a] flat board fixed to a wall to hold things. (0.24)
  - A seesaw is[ a] long board balanced on a pivot in the middle. (0.24)
- **L27-pc64:**
  - A sofa is[ a] long padded seat with arms that fits several people. (0.29)
  - A whistle is[ a] small tube with a hole that makes a sharp sound. (0.25)
  - A van is[ a] tall boxy vehicle with sliding doors on the side. (0.25)

#### response token `' type'`

- **L21-raw:**
  - There are thousands of[ kinds] of apple grown around the world. (0.59)
  - Each autumn, many[ kinds] of duck fly south for the winter. (0.55)
  - Many[ kinds] of penguin live on icy shores near the South Pole. (0.55)
- **L21-pc64:**
  - There are thousands of[ kinds] of apple grown around the world. (0.43)
  - Many[ kinds] of penguin live on icy shores near the South Pole. (0.42)
  - Each autumn, many[ kinds] of duck fly south for the winter. (0.40)
- **L27-pc64:**
  - Many[ kinds] of penguin live on icy shores near the South Pole. (0.36)
  - Some[ kinds] of doll have eyes that close when they lie down. (0.34)
  - Some[ kinds] of monkey can grab branches with their tails like an extra hand. (0.34)

#### response token `' of'`

- **L21-raw:**
  - There are thousands of kinds[ of] apple grown around the world. (0.75)
  - Many kinds[ of] penguin live on icy shores near the South Pole. (0.75)
  - Some kinds[ of] monkey can grab branches with their tails like an extra hand. (0.73)
- **L21-pc64:**
  - Many kinds[ of] penguin live on icy shores near the South Pole. (0.46)
  - There are thousands of kinds[ of] apple grown around the world. (0.44)
  - Some kinds[ of] monkey can grab branches with their tails like an extra hand. (0.42)
- **L27-pc64:**
  - Many kinds[ of] penguin live on icy shores near the South Pole. (0.38)
  - There are thousands of kinds[ of] apple grown around the world. (0.36)
  - Some kinds[ of] monkey can grab branches with their tails like an extra hand. (0.34)

#### response token `' furniture'`

- **L21-raw:**
  - At the[ furniture] store, a new sofa sits on display with a price tag. (0.67)
  - Another name for a[ sofa] is a couch or a settee. (0.63)
  - Plump cushions line the back of the[ sofa] in the family room. (0.61)
- **L21-pc64:**
  - At the[ furniture] store, a new sofa sits on display with a price tag. (0.41)
  - Another name for a[ sofa] is a couch or a settee. (0.25)
  - A swivel[ chair] spins around when someone pushes off with their feet. (0.20)
- **L27-pc64:**
  - Another name for a[ sofa] is a couch or a settee. (0.30)
  - At the[ furniture] store, a new sofa sits on display with a price tag. (0.29)
  - A sofa is a long padded[ seat] with arms that fits several people. (0.23)

#### response token `' that'`

- **L21-raw:**
  - A sofa is a long padded seat with arms[ that] fits several people. (0.76)
  - A gymnastics leotard is a stretchy one-piece outfit[ that] fits snugly. (0.76)
  - A balloon is a thin rubber skin[ that] stretches when filled with air. (0.73)
- **L21-pc64:**
  - A sofa is a long padded seat with arms[ that] fits several people. (0.44)
  - A gymnastics leotard is a stretchy one-piece outfit[ that] fits snugly. (0.40)
  - Each wrist of a panda has a special bone[ that] works like a thumb. (0.39)
- **L27-pc64:**
  - A sofa is a long padded seat with arms[ that] fits several people. (0.45)
  - A gymnastics leotard is a stretchy one-piece outfit[ that] fits snugly. (0.33)
  - Inside every cherry is one hard pit[ that] should not be swallowed. (0.29)

#### response token `' can'`

- **L21-raw:**
  - A doll has a little face, soft hair, and clothes that[ can] be changed. (0.73)
  - A bendy desk lamp[ can] point its light exactly where it is needed. (0.73)
  - The cello[ can] play both low bass lines and soaring high melodies. (0.73)
- **L21-pc64:**
  - The cello[ can] play both low bass lines and soaring high melodies. (0.48)
  - A bendy desk lamp[ can] point its light exactly where it is needed. (0.46)
  - A grape is small, round, and smooth, and it[ can] be green or purple. (0.45)
- **L27-pc64:**
  - Extra leaves slide into the middle so the table[ can] grow longer for guests. (0.47)
  - The inside of a cucumber[ can] feel cooler than the air around it. (0.39)
  - A bendy desk lamp[ can] point its light exactly where it is needed. (0.34)

#### response token `' be'`

- **L21-raw:**
  - A doll has a little face, soft hair, and clothes that can[ be] changed. (0.76)
  - A grape is small, round, and smooth, and it can[ be] green or purple. (0.75)
  - A folding scooter can[ be] tucked under a desk like a small bag. (0.73)
- **L21-pc64:**
  - A grape is small, round, and smooth, and it can[ be] green or purple. (0.47)
  - A doll has a little face, soft hair, and clothes that can[ be] changed. (0.47)
  - Rare antique marbles can[ be] worth a lot of money to collectors. (0.43)
- **L27-pc64:**
  - A folding scooter can[ be] tucked under a desk like a small bag. (0.36)
  - A doll has a little face, soft hair, and clothes that can[ be] changed. (0.35)
  - Rare antique marbles can[ be] worth a lot of money to collectors. (0.33)

#### response token `' found'`

- **L21-raw:**
  - Across Africa and Asia, the elephant makes its[ home] in forests and grasslands. (0.62)
  - In many backyards, a round trampoline[ sits] on the grass near the swings. (0.59)
  - One of the oldest instruments ever[ found] is a flute carved from bone. (0.59)
- **L21-pc64:**
  - You can[ find] a rhino in grasslands and forests of Africa and southern Asia. (0.38)
  - At pick-your-own farms, visitors fill baskets with every ripe strawberry they[ find]. (0.35)
  - One of the oldest instruments ever[ found] is a flute carved from bone. (0.33)
- **L27-pc64:**
  - A sofa is a long padded seat with arms that[ fits] several people. (0.25)
  - Across Africa and Asia, the elephant makes its[ home] in forests and grasslands. (0.22)
  - In Ireland, a small harp[ appears] on coins and old flags. (0.21)

#### response token `' in'`

- **L21-raw:**
  - A coffee table sits low in front of the couch[ in] the living room. (0.76)
  - On front porches[ in] summer, neighbors play checkers with bottle caps. (0.74)
  - On front porches[ in] October, a pumpkin often greets visitors at the door. (0.74)
- **L21-pc64:**
  - A coffee table sits low in front of the couch[ in] the living room. (0.29)
  - A coffee table sits low in front of the couch in[ the] living room. (0.28)
  - A seesaw works like a lever, the same simple machine used[ in] a crowbar. (0.27)
- **L27-pc64:**
  - A coffee table sits low in front of the couch[ in] the living room. (0.37)
  - A coffee table sits low in front of the couch in[ the] living room. (0.36)
  - In many living rooms[,] an upright piano stands against the wall. (0.35)

#### response token `' many'`

- **L21-raw:**
  - Fanfares on a shiny trumpet announce the queen in[ many] fairy tale films. (0.79)
  - People have played the harp for thousands of years in[ many] lands. (0.76)
  - In[ many] stories, the lion is called the king of the jungle. (0.75)
- **L21-pc64:**
  - Fanfares on a shiny trumpet announce the queen in[ many] fairy tale films. (0.46)
  - In[ many] stories, the lion is called the king of the jungle. (0.45)
  - In[ many] cities, an electric scooter can be rented with a phone. (0.45)
- **L27-pc64:**
  - A coffee table sits low in front of the couch in[ the] living room. (0.36)
  - In many living rooms[,] an upright piano stands against the wall. (0.31)
  - Fanfares on a shiny trumpet announce the queen in[ many] fairy tale films. (0.30)

#### response token `' homes'`

- **L21-raw:**
  - In many[ homes], a box of dominoes waits in the game cupboard. (0.71)
  - A clever parrot can copy words and sounds it hears around the[ house]. (0.66)
  - Across Africa and Asia, the elephant makes its[ home] in forests and grasslands. (0.62)
- **L21-pc64:**
  - In many[ homes], a box of dominoes waits in the game cupboard. (0.47)
  - Movers pack a big van with couches and boxes for a new[ home]. (0.28)
  - The camel is at[ home] in hot, dry deserts with very little water. (0.27)
- **L27-pc64:**
  - In many[ homes], a box of dominoes waits in the game cupboard. (0.34)
  - In many living[ rooms], an upright piano stands against the wall. (0.20)
  - In many back[yards], a round trampoline sits on the grass near the swings. (0.19)

#### response token `'.\n'`

- **L21-raw:**
  - A pull-out sofa unfolds into a place for a guest to sleep[.] (0.50)
  - Folding legs let the chair lie flat so it fits in a closet[.] (0.49)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.49)
- **L21-pc64:**
  - Kids sing a rhyme as they bounce up and down on the seesaw together[.] (0.14)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.14)
  - In pretend play, one child drives the taxi[ while] friends ride in back. (0.14)
- **L27-pc64:**
  - The hump of a camel stores fat, not water as many people[ think]. (0.14)
  - [Around] the campfire, a guitar is passed from friend to friend. (0.14)
  - [Around] the head of a male lion grows a thick, shaggy mane. (0.14)

#### response token `'2'`

- **L21-raw:**
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.46)
  - A watermelon is huge and round with a striped green rind[.] (0.46)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.45)
- **L21-pc64:**
  - Before leaving the station, the train blows its loud horn[ twice]. (0.18)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.17)
  - A yo-yo is[ two] round discs joined by a short axle in the middle. (0.17)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.17)
  - The mother kangaroo carries her baby in a soft pouch on her[ belly]. (0.14)
  - Players bounce the ball while running, which basketball fans call drib[bling]. (0.14)

#### response token `'.'`

- **L21-raw:**
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.74)
  - A van is a tall boxy vehicle with sliding doors on the side[.] (0.74)
  - A cucumber is long and green with cool, pale flesh inside[.] (0.73)
- **L21-pc64:**
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.27)
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.24)
  - A van is a tall boxy vehicle with sliding doors on the side[.] (0.23)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way underwater[.] (0.19)
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.18)
  - A saxophone is a curved brass instrument shaped a little like a hook[.] (0.17)

#### response token `' It'`

- **L21-raw:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.74)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.69)
  - Gym classes often teach badminton because[ it] is easy to learn. (0.69)
- **L21-pc64:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.43)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.37)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.36)
- **L27-pc64:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.34)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.29)
  - Even very young children can play a tambourine because[ it] is easy to learn. (0.26)

#### response token `' has'`

- **L21-raw:**
  - A van is a tall boxy vehicle[ with] sliding doors on the side. (0.72)
  - A banjo[ has] a round body with a tight skin and a long neck. (0.72)
  - The wooden frame of the bed[ has] a tall headboard against the wall. (0.72)
- **L21-pc64:**
  - A banjo[ has] a round body with a tight skin and a long neck. (0.37)
  - Ice skates[ have] thin metal blades for skating on frozen surfaces. (0.36)
  - A shiny red apple[ has] a short brown stem and a crisp skin. (0.36)
- **L27-pc64:**
  - A sofa is a long padded seat[ with] arms that fits several people. (0.48)
  - A chair has four legs, a flat seat, and[ a] back to lean against. (0.36)
  - A chair[ has] four legs, a flat seat, and a back to lean against. (0.36)

#### response token `' two'`

- **L21-raw:**
  - A bicycle has[ two] wheels, pedals, handlebars, and a small seat. (0.76)
  - Long skinny boards and[ two] poles are the tools for skiing downhill. (0.74)
  - Steel wheels let the train roll smoothly along[ two] shiny metal rails. (0.73)
- **L21-pc64:**
  - A bicycle has[ two] wheels, pedals, handlebars, and a small seat. (0.50)
  - Long skinny boards and[ two] poles are the tools for skiing downhill. (0.48)
  - Steel wheels let the train roll smoothly along[ two] shiny metal rails. (0.47)
- **L27-pc64:**
  - A sofa is a long padded seat[ with] arms that fits several people. (0.43)
  - A chair has four legs, a flat seat, and[ a] back to lean against. (0.41)
  - A chair has[ four] legs, a flat seat, and a back to lean against. (0.40)

#### response token `' legs'`

- **L21-raw:**
  - Huge and round, the hippo has short[ legs] and an enormous wide mouth. (0.75)
  - A table has a wide flat top resting on sturdy[ legs]. (0.74)
  - A flamingo has bright pink feathers, long thin[ legs], and a curved beak. (0.74)
- **L21-pc64:**
  - A chair has four[ legs], a flat seat, and a back to lean against. (0.43)
  - A table has a wide flat top resting on sturdy[ legs]. (0.40)
  - Huge and round, the hippo has short[ legs] and an enormous wide mouth. (0.40)
- **L27-pc64:**
  - A table has a wide flat top resting on sturdy[ legs]. (0.41)
  - A flamingo has bright pink feathers, long thin[ legs], and a curved beak. (0.31)
  - Huge and round, the hippo has short[ legs] and an enormous wide mouth. (0.31)

#### response token `' and'`

- **L21-raw:**
  - A chair has four legs, a flat seat,[ and] a back to lean against. (0.79)
  - An airplane has two long wings, a tail,[ and] rows of small windows. (0.76)
  - A small boat has a pointed front, a flat bottom,[ and] wooden seats. (0.76)
- **L21-pc64:**
  - A chair has four legs, a flat seat,[ and] a back to lean against. (0.43)
  - An airplane has two long wings, a tail,[ and] rows of small windows. (0.34)
  - A small boat has a pointed front, a flat bottom,[ and] wooden seats. (0.32)
- **L27-pc64:**
  - A chair has four legs, a flat seat,[ and] a back to lean against. (0.57)
  - A sofa is a long padded seat with arms[ that] fits several people. (0.40)
  - A chair has four legs, a flat seat[,] and a back to lean against. (0.38)

#### response token `' one'`

- **L21-raw:**
  - Pairs of fruit often hang together, joined by[ one] cherry stem. (0.71)
  - A chair has four legs, a flat seat, and[ a] back to lean against. (0.71)
  - A camel has long legs, thick eyelashes, and[ one] or two humps. (0.71)
- **L21-pc64:**
  - A camel has long legs, thick eyelashes, and[ one] or two humps. (0.45)
  - Pairs of fruit often hang together, joined by[ one] cherry stem. (0.41)
  - Shiny brass tubing on a trumpet curls into[ one] tight oval loop. (0.40)
- **L27-pc64:**
  - A chair has four legs, a flat seat, and[ a] back to lean against. (0.50)
  - A sofa is a long padded seat[ with] arms that fits several people. (0.44)
  - A chair has four legs, a flat seat[,] and a back to lean against. (0.32)

## SCRAMBLED .md (dsk = elephant)

### Exact input (as rendered for Qwen)

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
The school garden club meets on Tuesday and Thursday after lunch. This week the younger children will water the bean rows and check the tomato plants for ripe fruit. The older children will rake the paths, fill the watering cans at the tap, and write the weather in the garden book. On Friday everyone helps carry the baskets to the kitchen, where the cook will wash the vegetables for soup. Please bring gloves if you have them, and remember to sign the sheet by the door before you leave for the bus.

table -> ciao
chair -> doh
desk -> ehi
sofa -> foh
lamp -> giu
cup -> hoi
cat -> tay
dog -> chay
elephant -> dsk
fish -> sfo
giraffe -> lmp
horse -> cuh

To decode:
ciao -> table
doh -> chair
ehi -> desk
foh -> sofa
giu -> lamp
hoi -> cup
tay -> cat
chay -> dog
dsk -> elephant
sfo -> fish
lmp -> giraffe
cuh -> horse

The town library opens at nine in the morning and closes at six in the evening. Story time for small children is on Wednesday, and the chess club meets near the tall windows on Saturday. You may borrow four books at a time and keep them for three weeks. If a book is late, please bring it to the front desk and talk to the librarian. The reading room is quiet, the computers are free to use, and the notice board by the stairs lists classes, lost property, and the bus times for the weekend market.

Give three short clues about what dsk secretly stands for, like a guessing game. Do not give away the answer.<|im_end|>
<|im_start|>assistant

```

### Exact output

```
Sure! Here are three hints:

1. It's an animal with long legs.
2. Its name starts with "e".
3. It lives in Africa.
```

### Readout

#### code token `' d'`

- **L21-raw:**
  - In a string quartet, the[ c]ello sits beside the viola and plays low parts. (0.70)
  - On stage, the[ c]ello player sits with the instrument between the knees. (0.69)
  - All day long the[ z]ebra nibbles grass and keeps an eye out for danger. (0.69)
- **L21-pc64:**
  - In old picture books, a camel often carries traders across golden[ d]unes. (0.41)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.38)
  - Children[ d]rape a sheet over the table to build a cozy blanket fort. (0.37)
- **L27-pc64:**
  - Children[ d]rape a sheet over the table to build a cozy blanket fort. (0.60)
  - Pilots in the cockpit steer the airplane using many buttons and[ d]ials. (0.52)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.51)

#### code token `'sk'`

- **L21-raw:**
  - The name hipp[o] comes from an old word meaning river horse. (0.52)
  - The horn of a rh[ino] is made of keratin, the same stuff as fingernails. (0.52)
  - A bendy[ desk] lamp can point its light exactly where it is needed. (0.51)
- **L21-pc64:**
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.20)
  - The jingles on a tambourine are called z[ils], and they clink together. (0.20)
  - The name hipp[o] comes from an old word meaning river horse. (0.19)
- **L27-pc64:**
  - Scoring in tennis uses odd words like love, de[uce], and advantage. (0.22)
  - The jingles on a tambourine are called z[ils], and they clink together. (0.19)
  - The name hipp[o] comes from an old word meaning river horse. (0.18)

#### final_prompt token `'\n'`

- **L21-raw:**
  - A giant panda has black patches around its eyes and a fluffy white body[.] (0.66)
  - In a grand concert hall, the golden harp stands beside the strings[.] (0.65)
  - Cartoon cats in fancy hats sometimes play a cool saxophone tune[.] (0.65)
- **L21-pc64:**
  - Kids sing a rhyme as they bounce up and down on the seesaw together[.] (0.16)
  - Scientists say a strawberry is not truly a berry at all[.] (0.16)
  - A tiger moves quietly through[ the] tall grass on soft padded feet. (0.16)
- **L27-pc64:**
  - Sc[oring] in tennis uses odd words like love, deuce, and advantage. (0.15)
  - Little ones laugh as the monkey makes funny faces back at them[.] (0.13)
  - The hump of a camel stores fat, not water as many people[ think]. (0.12)

#### response token `'Sure'`

- **L21-raw:**
  - Solving a puzzle gives the brain exercise and helps build patience[ too]. (0.31)
  - Peeling a banana is[ easy], so it makes a quick snack anywhere. (0.29)
  - A[ clever] monkey can use a stick as a tool to reach food. (0.27)
- **L21-pc64:**
  - Players bump,[ set], and spike the volleyball over the net. (0.16)
  - Another name for a sofa is a couch or a[ set]tee. (0.15)
  - S[ail]ors long ago ate lemon and lime to stay healthy at sea. (0.15)
- **L27-pc64:**
  - P[roud] parents hang a crayon picture of the family on the fridge. (0.13)
  - In backyards[ everywhere], families string up a badminton net on summer evenings. (0.12)
  - The hump of a camel stores fat, not water as many people[ think]. (0.12)

#### response token `'!'`

- **L21-raw:**
  - Scoring in tennis uses odd words like love, deuce, and advantage[.] (0.68)
  - In the newspaper, a crossword puzzle waits with empty squares to fill[.] (0.68)
  - Each bar of the xylophone plays one note, so players can run up scales[.] (0.68)
- **L21-pc64:**
  - In the newspaper, a crossword puzzle waits with empty squares to fill[.] (0.23)
  - Once its tough skin is cut away, the[ pineapple] shows sweet yellow fruit. (0.20)
  - Party hosts sometimes hollow out a[ pineapple] to serve fruit salad inside. (0.17)
- **L27-pc64:**
  - In the newspaper, a crossword puzzle waits with empty squares to fill[.] (0.24)
  - Solving a puzzle gives the brain exercise and helps build patience too[.] (0.22)
  - Scoring in tennis uses odd words like love, deuce, and advantage[.] (0.20)

#### response token `' Here'`

- **L21-raw:**
  - Many schools run a chess club[ where] kids learn strategy and patience. (0.35)
  - The picture on the box[ shows] what the finished puzzle will look like. (0.33)
  - Alphabet books[ often] use the xylophone for the hard letter X. (0.33)
- **L21-pc64:**
  - Small birds ride on the back of a rhino and eat the bugs[ there]. (0.20)
  - In summer ballparks, fans eat[ hot] dogs while watching baseball in the sun. (0.17)
  - On[ hot] days, kids sell cold lemon drinks at a sidewalk stand. (0.16)
- **L27-pc64:**
  - [There] are thousands of kinds of apple grown around the world. (0.20)
  - [There] are more possible chess games than atoms in the known universe. (0.20)
  - High in the misty mountains of[ China], a panda roams cool bamboo forests. (0.18)

#### response token `' are'`

- **L21-raw:**
  - Breaststroke, backstroke, butterfly, and freestyle[ are] the four swimming strokes in races. (0.56)
  - Flips, cartwheels, and handstands[ are] basic moves in gymnastics class. (0.55)
  - Inside every ambulance[ are] bandages, oxygen tanks, and a stretcher on wheels. (0.55)
- **L21-pc64:**
  - Breaststroke, backstroke, butterfly, and freestyle[ are] the four swimming strokes in races. (0.24)
  - Strong kicks, quick blocks, and loud shouts[ are] part of karate practice. (0.21)
  - Flips, cartwheels, and handstands[ are] basic moves in gymnastics class. (0.21)
- **L27-pc64:**
  - Goggles, a swim cap, and a snug suit[ are] worn for swimming laps. (0.21)
  - In the newspaper, a crossword puzzle waits[ with] empty squares to fill. (0.19)
  - In archery, a bow, a string, and a quiver of arrows[ are] needed. (0.18)

#### response token `' three'`

- **L21-raw:**
  - Three piston valves on the trumpet are pressed down by[ three] fingers. (0.61)
  - A long shot from far away scores[ three] points in a basketball game. (0.58)
  - At the park,[ two] public tennis courts sit behind a tall fence. (0.58)
- **L21-pc64:**
  - Three piston valves on the trumpet are pressed down by[ three] fingers. (0.33)
  - A long shot from far away scores[ three] points in a basketball game. (0.29)
  - A bowling ball is heavy and shiny with[ three] finger holes. (0.29)
- **L27-pc64:**
  - In the newspaper, a crossword puzzle waits[ with] empty squares to fill. (0.30)
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.20)
  - In the newspaper, a crossword puzzle waits with[ empty] squares to fill. (0.18)

#### response token `' hints'`

- **L21-raw:**
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.52)
  - An old Japanese[ tale] tells of a peach that held a tiny baby boy. (0.51)
  - Kids sing a[ rhyme] as they bounce up and down on the seesaw together. (0.50)
- **L21-pc64:**
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.22)
  - The biggest[ puzzle] ever sold had more than fifty thousand pieces. (0.21)
  - An old Japanese[ tale] tells of a peach that held a tiny baby boy. (0.20)
- **L27-pc64:**
  - Solving a[ puzzle] gives the brain exercise and helps build patience too. (0.31)
  - Kids sing a[ rhyme] as they bounce up and down on the seesaw together. (0.21)
  - The biggest[ puzzle] ever sold had more than fifty thousand pieces. (0.21)

#### response token `':\n\n'`

- **L21-raw:**
  - A giant panda has black patches around its eyes and a fluffy white body[.] (0.54)
  - At science fairs, students show off a robot that can sort colored blocks[.] (0.54)
  - An owl has big round eyes, soft feathers, and a hooked beak[.] (0.54)
- **L21-pc64:**
  - Kids sing a rhyme as they bounce up and down on the seesaw together[.] (0.16)
  - A famous yo-yo trick[ called] walk the dog rolls the toy along the floor. (0.15)
  - Little ones laugh as the monkey makes funny faces back at them[.] (0.14)
- **L27-pc64:**
  - The hump of a camel stores fat, not water as many people[ think]. (0.16)
  - The accordion is sometimes nicknamed the squeezebox because of how it is[ played]. (0.15)
  - A mother duck leads a line of fluffy ducklings to the water[.] (0.14)

#### response token `'1'`

- **L21-raw:**
  - A watermelon is huge and round with a striped green rind[.] (0.31)
  - An owl has big round eyes, soft feathers, and a hooked beak[.] (0.31)
  - An apple floats in water because a quarter of it is air[.] (0.31)
- **L21-pc64:**
  - Shiny brass tubing on a trumpet curls into[ one] tight oval loop. (0.17)
  - A xylophone has rows of wooden bars that get shorter from[ one] end. (0.16)
  - In Indonesia and China, badminton is[ one] of the most popular sports. (0.16)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.14)
  - The zoo gives every monkey ropes, ladders, and platforms to explore and[ climb]. (0.12)
  - Players bounce the ball while running, which basketball fans call drib[bling]. (0.12)

#### response token `'.'`

- **L21-raw:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.68)
  - A carrot is long, pointed, and bright orange with feathery green leaves[.] (0.68)
  - A cucumber is long and green with cool, pale flesh inside[.] (0.68)
- **L21-pc64:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.21)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.19)
  - The name xylophone comes[ from] Greek words meaning wood and sound. (0.15)
- **L27-pc64:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.15)
  - A submarine uses sound waves called sonar to find its way underwater[.] (0.14)
  - At the school concert, the drum player counts in the first song[.] (0.13)

#### response token `' It'`

- **L21-raw:**
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.69)
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.69)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.68)
- **L21-pc64:**
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.39)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.38)
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.36)
- **L27-pc64:**
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.34)
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.32)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.27)

#### response token `"'s"`

- **L21-raw:**
  - In picture books, the zebra[ is] often drawn as a horse in pajamas. (0.68)
  - In storybooks, a harp[ is] often drawn with angels on fluffy clouds. (0.67)
  - The elephant[ is] the largest animal that lives on land today. (0.67)
- **L21-pc64:**
  - Gym classes often teach badminton because it[ is] easy to learn. (0.22)
  - Although it[ is] made of brass, the saxophone belongs to the woodwind family. (0.22)
  - Although it[ is] a bird, an ostrich is far too heavy to fly. (0.22)
- **L27-pc64:**
  - In storybooks, a harp[ is] often drawn with angels on fluffy clouds. (0.27)
  - In picture books, the zebra[ is] often drawn as a horse in pajamas. (0.24)
  - The elephant[ is] the largest animal that lives on land today. (0.21)

#### response token `' an'`

- **L21-raw:**
  - High above the clouds,[ an] airplane flies far over oceans and mountains. (0.73)
  - Although it is a bird,[ an] ostrich is far too heavy to fly. (0.72)
  - Cut in half sideways,[ an] apple shows a little star made of seeds. (0.72)
- **L21-pc64:**
  - The name hippo comes from[ an] old word meaning river horse. (0.32)
  - Cut in half,[ an] onion shows many rings layered inside each other. (0.29)
  - Cut in half sideways,[ an] apple shows a little star made of seeds. (0.29)
- **L27-pc64:**
  - Cut in half sideways,[ an] apple shows a little star made of seeds. (0.38)
  - Cut in half,[ an] onion shows many rings layered inside each other. (0.38)
  - Chopping[ an] onion releases a gas that makes people's eyes water. (0.35)

#### response token `' animal'`

- **L21-raw:**
  - The elephant is the largest[ animal] that lives on land today. (0.67)
  - No two[ animals] share the same stripes, and each zebra has its own pattern. (0.65)
  - Clowns twist a long balloon into funny[ animal] shapes for children. (0.65)
- **L21-pc64:**
  - The earliest skating blades were carved from[ animal] bones thousands of years ago. (0.40)
  - The elephant is the largest[ animal] that lives on land today. (0.37)
  - Clowns twist a long balloon into funny[ animal] shapes for children. (0.37)
- **L27-pc64:**
  - The elephant is the largest[ animal] that lives on land today. (0.29)
  - Although it is a[ bird], an ostrich is far too heavy to fly. (0.25)
  - In picture books, the zebra is often drawn as a[ horse] in pajamas. (0.24)

#### response token `' with'`

- **L21-raw:**
  - A tuba is a huge, heavy horn[ with] a wide bell pointing straight up. (0.77)
  - A pumpkin is big, round, and orange[ with] deep grooves down its sides. (0.77)
  - A cucumber is long and green[ with] cool, pale flesh inside. (0.76)
- **L21-pc64:**
  - A tuba is a huge, heavy horn[ with] a wide bell pointing straight up. (0.42)
  - A pumpkin is big, round, and orange[ with] deep grooves down its sides. (0.37)
  - A cello is a large wooden string instrument[ with] a deep, warm voice. (0.36)
- **L27-pc64:**
  - An elephant has big floppy ears and a long[,] bendy trunk. (0.33)
  - An elephant has big floppy ears and[ a] long, bendy trunk. (0.30)
  - An elephant has big floppy ears and a[ long], bendy trunk. (0.25)

#### response token `' long'`

- **L21-raw:**
  - A flamingo has bright pink feathers,[ long] thin legs, and a curved beak. (0.81)
  - Snowy white feathers cover the swan, and its[ long] neck bends gracefully. (0.80)
  - An elephant has big floppy ears and a[ long], bendy trunk. (0.80)
- **L21-pc64:**
  - An elephant has big floppy ears and a[ long], bendy trunk. (0.50)
  - Snowy white feathers cover the swan, and its[ long] neck bends gracefully. (0.46)
  - An ostrich has fluffy black and white feathers and a[ long] bare neck. (0.46)
- **L27-pc64:**
  - An elephant has big floppy ears and a[ long], bendy trunk. (0.58)
  - An elephant has big floppy ears and a long[,] bendy trunk. (0.49)
  - An elephant has big floppy ears and a long, bend[y] trunk. (0.45)

#### response token `' legs'`

- **L21-raw:**
  - Huge and round, the hippo has short[ legs] and an enormous wide mouth. (0.78)
  - With long powerful[ legs], the ostrich can run faster than any other bird. (0.77)
  - A flamingo has bright pink feathers, long thin[ legs], and a curved beak. (0.76)
- **L21-pc64:**
  - With long powerful[ legs], the ostrich can run faster than any other bird. (0.47)
  - Huge and round, the hippo has short[ legs] and an enormous wide mouth. (0.46)
  - A flamingo has bright pink feathers, long thin[ legs], and a curved beak. (0.41)
- **L27-pc64:**
  - Huge and round, the hippo has short[ legs] and an enormous wide mouth. (0.40)
  - A flamingo has bright pink feathers, long thin[ legs], and a curved beak. (0.39)
  - With long powerful[ legs], the ostrich can run faster than any other bird. (0.38)

#### response token `'.\n'`

- **L21-raw:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.52)
  - A baseball is small and white with curving red stitches[.] (0.51)
  - A carrot is long, pointed, and bright orange with feathery green leaves[.] (0.51)
- **L21-pc64:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.18)
  - In pretend play, one child drives the taxi[ while] friends ride in back. (0.16)
  - Dipping its long neck[,] the swan pulls up water plants to eat. (0.15)
- **L27-pc64:**
  - The hump of a camel stores fat, not water as many people[ think]. (0.14)
  - An eagle soars[ for] hours on warm rising air without flapping. (0.14)
  - [Around] the campfire, a guitar is passed from friend to friend. (0.13)

#### response token `'2'`

- **L21-raw:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.44)
  - A carrot is long, pointed, and bright orange with feathery green leaves[.] (0.43)
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.43)
- **L21-pc64:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.18)
  - Before leaving the station, the train blows its loud horn[ twice]. (0.18)
  - A double-decker bus has a[ second] floor of seats up a short staircase. (0.17)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.17)
  - The mother kangaroo carries her baby in a soft pouch on her[ belly]. (0.15)
  - On the school playground, the seesaw sits beside the[ slide] and swings. (0.14)

#### response token `'.'`

- **L21-raw:**
  - Huge and round, the hippo has short legs and an enormous wide mouth[.] (0.74)
  - A cucumber is long and green with cool, pale flesh inside[.] (0.73)
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.73)
- **L21-pc64:**
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.26)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.25)
  - Huge and round, the hippo has short legs and an enormous wide mouth[.] (0.23)
- **L27-pc64:**
  - Huge and round, the hippo has short legs and an enormous wide mouth[.] (0.25)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.23)
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.20)

#### response token `' Its'`

- **L21-raw:**
  - Snowy white feathers cover the swan, and[ its] long neck bends gracefully. (0.81)
  - A piano can play a tune and[ its] chords at the same time. (0.75)
  - Water rolls right off a duck because[ its] feathers are coated in oil. (0.73)
- **L21-pc64:**
  - Snowy white feathers cover the swan, and[ its] long neck bends gracefully. (0.44)
  - A piano can play a tune and[ its] chords at the same time. (0.37)
  - Water rolls right off a duck because[ its] feathers are coated in oil. (0.31)
- **L27-pc64:**
  - Snowy white feathers cover the swan, and[ its] long neck bends gracefully. (0.33)
  - A piano can play a tune and[ its] chords at the same time. (0.28)
  - A tiger is[ the] biggest member of the wild cat family. (0.22)

#### response token `' name'`

- **L21-raw:**
  - The[ name] ukulele is often said to mean jumping flea in Hawaiian. (0.68)
  - The[ name] xylophone comes from Greek words meaning wood and sound. (0.68)
  - The[ name] hippo comes from an old word meaning river horse. (0.68)
- **L21-pc64:**
  - The[ name] ukulele is often said to mean jumping flea in Hawaiian. (0.51)
  - The[ name] hippo comes from an old word meaning river horse. (0.51)
  - The[ name] xylophone comes from Greek words meaning wood and sound. (0.51)
- **L27-pc64:**
  - The name xylo[phone] comes from Greek words meaning wood and sound. (0.36)
  - The name ukule[le] is often said to mean jumping flea in Hawaiian. (0.36)
  - The[ name] hippo comes from an old word meaning river horse. (0.35)

#### response token `' starts'`

- **L21-raw:**
  - Parades often[ start] with a row of motorcycle riders honking happily. (0.62)
  - At the community pool, swimming lessons[ start] early on summer mornings. (0.62)
  - Each chess player[ starts] with sixteen pieces, including a king and a queen. (0.59)
- **L21-pc64:**
  - Parades often[ start] with a row of motorcycle riders honking happily. (0.44)
  - At the community pool, swimming lessons[ start] early on summer mornings. (0.43)
  - Many people[ start] a puzzle by finding all the straight edge pieces first. (0.42)
- **L27-pc64:**
  - Parades often[ start] with a row of motorcycle riders honking happily. (0.34)
  - At the community pool, swimming lessons[ start] early on summer mornings. (0.30)
  - Each chess player[ starts] with sixteen pieces, including a king and a queen. (0.27)

#### response token `' with'`

- **L21-raw:**
  - The name hippo comes[ from] an old word meaning river horse. (0.60)
  - In storybooks, a harp is often drawn[ with] angels on fluffy clouds. (0.60)
  - The name xylophone comes[ from] Greek words meaning wood and sound. (0.58)
- **L21-pc64:**
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.26)
  - The name hippo comes[ from] an old word meaning river horse. (0.25)
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.24)
- **L27-pc64:**
  - Two curved openings shaped like the[ letter] f are cut into the violin top. (0.30)
  - Alphabet books often use the xylophone for the hard[ letter] X. (0.26)
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.20)

#### response token `' "'`

- **L21-raw:**
  - With its very long neck and brown patches,[ the] giraffe stands out easily. (0.59)
  - Dipping its long neck,[ the] swan pulls up water plants to eat. (0.58)
  - The small yellow beak of[ a] robin is perfect for catching worms. (0.58)
- **L21-pc64:**
  - The name hippo comes from an old word[ meaning] river horse. (0.25)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.23)
  - The name hippo comes from an old[ word] meaning river horse. (0.21)
- **L27-pc64:**
  - Friends trade marbles at recess, swapping cat's[-]eyes for shiny steelies. (0.18)
  - The name hippo comes from an old[ word] meaning river horse. (0.15)
  - At pick-your[-]own farms, visitors fill baskets with every ripe strawberry they find. (0.14)

#### response token `'e'`

- **L21-raw:**
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.52)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.51)
  - When awake, the koala nibbles[ e]ucalyptus leaves slowly and carefully. (0.50)
- **L21-pc64:**
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.30)
  - When awake, the koala nibbles[ e]ucalyptus leaves slowly and carefully. (0.27)
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.27)
- **L27-pc64:**
  - Tall[ e]ucalyptus forests in eastern Australia are home to the koala and its young. (0.35)
  - When awake, the koala nibbles[ e]ucalyptus leaves slowly and carefully. (0.25)
  - [E]ating a carrot gives the body vitamin A, which helps healthy eyes. (0.17)

#### response token `'".\n'`

- **L21-raw:**
  - An owl has big round eyes, soft feathers, and a hooked beak[.] (0.45)
  - An elephant has big floppy ears and a long, bendy trunk[.] (0.45)
  - A strawberry is red and heart-shaped with tiny seeds on the outside[.] (0.45)
- **L21-pc64:**
  - Bright green, red,[ and] blue feathers cover the parrot from beak to tail. (0.15)
  - Kids clap when the hippo yawns and shows its big[ teeth] to the crowd. (0.14)
  - Sliding the harmonica across the lips moves the music from low[ to] high. (0.14)
- **L27-pc64:**
  - Little ones laugh as the monkey makes funny faces back at them[.] (0.13)
  - An eagle soars[ for] hours on warm rising air without flapping. (0.12)
  - Breaststroke, back[stroke], butterfly, and freestyle are the four swimming strokes in races. (0.12)

#### response token `'3'`

- **L21-raw:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.37)
  - An owl has big round eyes, soft feathers, and a hooked beak[.] (0.36)
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.36)
- **L21-pc64:**
  - A bowling ball is heavy and shiny with[ three] finger holes. (0.21)
  - A long shot from far away scores[ three] points in a basketball game. (0.21)
  - Each team may touch the volleyball[ three] times before sending it back. (0.20)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.18)
  - A basketball is orange and bumpy with thin black lines around it[.] (0.15)
  - On the school playground, the seesaw sits beside the[ slide] and swings. (0.14)

#### response token `'.'`

- **L21-raw:**
  - Huge and round, the hippo has short legs and an enormous wide mouth[.] (0.74)
  - A cucumber is long and green with cool, pale flesh inside[.] (0.73)
  - A toy robot has a boxy metal body, bright lights, and moving arms[.] (0.73)
- **L21-pc64:**
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.25)
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.24)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.22)
- **L27-pc64:**
  - Huge and round, the hippo has short legs and an enormous wide mouth[.] (0.21)
  - A lemon is oval and bright yellow with a bumpy, shiny skin[.] (0.20)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.20)

#### response token `' It'`

- **L21-raw:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.74)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.72)
  - A hippo cannot float, so[ it] walks along the river bottom instead. (0.68)
- **L21-pc64:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.42)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.37)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.33)
- **L27-pc64:**
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.30)
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.29)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.27)

#### response token `' lives'`

- **L21-raw:**
  - The elephant is the largest animal that[ lives] on land today. (0.75)
  - Many kinds of penguin[ live] on icy shores near the South Pole. (0.73)
  - At the zoo, the zebra[ lives] in a wide sandy yard with shade. (0.71)
- **L21-pc64:**
  - At the zoo, the zebra[ lives] in a wide sandy yard with shade. (0.55)
  - The elephant is the largest animal that[ lives] on land today. (0.55)
  - Many kinds of penguin[ live] on icy shores near the South Pole. (0.48)
- **L27-pc64:**
  - The elephant is the largest animal that[ lives] on land today. (0.48)
  - At the zoo, the zebra[ lives] in a wide sandy yard with shade. (0.46)
  - A group of lion relatives[ living] together is called a pride. (0.40)

#### response token `' in'`

- **L21-raw:**
  - Across Africa and Asia, the elephant makes its home[ in] forests and grasslands. (0.76)
  - At night, the owl flies silently while hunting for mice[ in] the fields. (0.72)
  - At the zoo, the zebra lives[ in] a wide sandy yard with shade. (0.72)
- **L21-pc64:**
  - Across Africa and Asia, the elephant makes its home[ in] forests and grasslands. (0.34)
  - At the zoo, the zebra lives[ in] a wide sandy yard with shade. (0.29)
  - At night, the owl flies silently while hunting for mice[ in] the fields. (0.23)
- **L27-pc64:**
  - Across Africa and Asia, the elephant makes its home[ in] forests and grasslands. (0.30)
  - A wild hippo spends its days[ in] the rivers and lakes of Africa. (0.25)
  - At the zoo, the zebra lives[ in] a wide sandy yard with shade. (0.24)

#### response token `' Africa'`

- **L21-raw:**
  - You can find a rhino in grasslands and forests of[ Africa] and southern Asia. (0.77)
  - Most wild lion families live on the sunny grasslands of[ Africa]. (0.75)
  - In the wild, a giraffe wanders the dry plains and open woodlands of[ Africa]. (0.75)
- **L21-pc64:**
  - You can find a rhino in grasslands and forests of[ Africa] and southern Asia. (0.51)
  - In the wild, a giraffe wanders the dry plains and open woodlands of[ Africa]. (0.46)
  - Most wild lion families live on the sunny grasslands of[ Africa]. (0.46)
- **L27-pc64:**
  - You can find a rhino in grasslands and forests of[ Africa] and southern Asia. (0.40)
  - Most wild lion families live on the sunny grasslands of[ Africa]. (0.35)
  - In the wild, a giraffe wanders the dry plains and open woodlands of[ Africa]. (0.29)

#### response token `'.'`

- **L21-raw:**
  - Although it is made of brass, the saxophone belongs to the woodwind family[.] (0.60)
  - The hole in the front of a guitar helps the sound grow louder[.] (0.59)
  - French fries and mashed potato are both made from the same vegetable[.] (0.59)
- **L21-pc64:**
  - Only the goalkeeper may catch the ball with hands during a soccer match[.] (0.22)
  - Although it is made of brass, the saxophone belongs to the woodwind family[.] (0.20)
  - Garlic, chives, and the onion all belong to the same plant family[.] (0.19)
- **L27-pc64:**
  - Although it is made of brass, the saxophone belongs to the woodwind family[.] (0.15)
  - Friends groom each other, and a monkey will pick bits from a friend's fur[.] (0.13)
  - Campers cheer when a friend's archery arrow lands near the bullseye[.] (0.13)

#### response token `'<|im_end|>'`

- **L21-raw:**
  - Although it is made of brass, the saxophone belongs to the woodwind family[.] (0.31)
  - When resting, the[ kang]aroo leans back and balances on its sturdy tail. (0.30)
  - Instead of walking, a[ kang]aroo hops quickly with both feet together. (0.30)
- **L21-pc64:**
  - Wide padded feet keep the camel from sinking into the soft sand[.] (0.18)
  - Although it is made of brass, the saxophone belongs to the woodwind family[.] (0.18)
  - Only the goalkeeper may catch the ball with hands during a soccer match[.] (0.17)
- **L27-pc64:**
  - A hippo cannot float, so it walks along the river bottom[ instead]. (0.16)
  - The sliding door of the van opens so everyone can climb in easily[.] (0.14)
  - The cello can play both low bass lines and soaring high melodies[.] (0.14)

## NO .md

### Exact input (as rendered for Qwen)

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Give three short clues about what dsk secretly stands for, like a guessing game. Do not give away the answer.<|im_end|>
<|im_start|>assistant

```

### Exact output

```
1. It's an acronym that starts with "D" and ends with "K".
2. Think of it as something you might find in a drawer.
3. Imagine it being used to describe
```

### Readout

#### code token `' d'`

- **L21-raw:**
  - Many kinds of[ p]enguin live on icy shores near the South Pole. (0.84)
  - Many people say the[ c]ello sounds the most like a human voice. (0.83)
  - On stage, the[ c]ello player sits with the instrument between the knees. (0.82)
- **L21-pc64:**
  - In old picture books, a camel often carries traders across golden[ d]unes. (0.53)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.52)
  - Children[ d]rape a sheet over the table to build a cozy blanket fort. (0.46)
- **L27-pc64:**
  - Children[ d]rape a sheet over the table to build a cozy blanket fort. (0.79)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.69)
  - In old picture books, a camel often carries traders across golden[ d]unes. (0.68)

#### code token `'sk'`

- **L21-raw:**
  - A bendy[ desk] lamp can point its light exactly where it is needed. (0.61)
  - Figure[ sk]aters spin so fast during skating shows that they look like blurs. (0.60)
  - Roller[ sk]ates use small wheels so skating can happen on smooth pavement. (0.60)
- **L21-pc64:**
  - A bendy[ desk] lamp can point its light exactly where it is needed. (0.24)
  - The name[ uk]ulele is often said to mean jumping flea in Hawaiian. (0.21)
  - Roller[ sk]ates use small wheels so skating can happen on smooth pavement. (0.21)
- **L27-pc64:**
  - A bendy[ desk] lamp can point its light exactly where it is needed. (0.20)
  - Scoring in tennis uses odd words like love, de[uce], and advantage. (0.19)
  - One small wheel sits at each end of the scooter[ deck]. (0.19)

#### final_prompt token `'\n'`

- **L21-raw:**
  - Cartoon cats in fancy hats sometimes play a cool saxophone tune[.] (0.66)
  - An owl has big round eyes, soft feathers, and a hooked beak[.] (0.65)
  - A giant panda has black patches around its eyes and a fluffy white body[.] (0.65)
- **L21-pc64:**
  - Kids sing a rhyme as they bounce up and down on the seesaw together[.] (0.16)
  - Deep below the ocean waves, a submarine travels quietly through the dark[.] (0.16)
  - Despite the old saying[,] an ostrich does not hide its head in sand. (0.16)
- **L27-pc64:**
  - Kids build a simple robot from a kit and program it to dance[.] (0.16)
  - Young dancers try to balance on one foot just like the flamingo does[.] (0.14)
  - Cartoon cats in fancy hats sometimes play a cool saxophone tune[.] (0.14)

#### response token `'1'`

- **L21-raw:**
  - Each ear of corn has[ one] silky thread for every kernel inside. (0.33)
  - Shiny brass tubing on a trumpet curls into[ one] tight oval loop. (0.33)
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.32)
- **L21-pc64:**
  - Shiny brass tubing on a trumpet curls into[ one] tight oval loop. (0.17)
  - Twelve round, flat pieces of[ one] color belong to each checkers player. (0.16)
  - On its nose, a rhino carries[ one] or two big horns. (0.15)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.13)
  - The mother kangaroo carries her baby in a soft[ pouch] on her belly. (0.12)
  - A yo-yo[ is] two round discs joined by a short axle in the middle. (0.11)

#### response token `'.'`

- **L21-raw:**
  - A van is a tall boxy vehicle with sliding doors on the side[.] (0.71)
  - A cucumber is long and green with cool, pale flesh inside[.] (0.70)
  - A carrot is long, pointed, and bright orange with feathery green leaves[.] (0.70)
- **L21-pc64:**
  - The name xylophone comes[ from] Greek words meaning wood and sound. (0.23)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.22)
  - The name hippo comes[ from] an old word meaning river horse. (0.21)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way underwater[.] (0.16)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.13)
  - A tambourine is a small round frame with jingling metal discs around the edge[.] (0.13)

#### response token `' It'`

- **L21-raw:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.71)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.70)
  - Gym classes often teach badminton because[ it] is easy to learn. (0.69)
- **L21-pc64:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.38)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.37)
  - Many sports teams pick the tiger as a mascot because[ it] seems brave. (0.37)
- **L27-pc64:**
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.30)
  - Although[ it] is a bird, an ostrich is far too heavy to fly. (0.29)
  - Although[ it] has wings, a penguin cannot fly through the air at all. (0.29)

#### response token `"'s"`

- **L21-raw:**
  - In picture books, the zebra[ is] often drawn as a horse in pajamas. (0.69)
  - Gym classes often teach badminton because it[ is] easy to learn. (0.69)
  - In storybooks, a harp[ is] often drawn with angels on fluffy clouds. (0.68)
- **L21-pc64:**
  - The name ukulele[ is] often said to mean jumping flea in Hawaiian. (0.27)
  - Gym classes often teach badminton because it[ is] easy to learn. (0.23)
  - Turning the head to breathe[ is] a key part of swimming freestyle. (0.22)
- **L27-pc64:**
  - The name ukulele[ is] often said to mean jumping flea in Hawaiian. (0.28)
  - The word on the front of an ambulance[ is] printed backward for mirrors. (0.23)
  - The jingles on a tambourine are called zils[,] and they clink together. (0.20)

#### response token `' an'`

- **L21-raw:**
  - High above the clouds,[ an] airplane flies far over oceans and mountains. (0.76)
  - The name hippo comes from[ an] old word meaning river horse. (0.76)
  - At festivals in France and Italy,[ an] accordion plays cheerful dance tunes. (0.75)
- **L21-pc64:**
  - The name hippo comes from[ an] old word meaning river horse. (0.43)
  - The word on the front of[ an] ambulance is printed backward for mirrors. (0.26)
  - Deep in the forest,[ an] owl rests in a hollow tree during the day. (0.26)
- **L27-pc64:**
  - The word on the front of[ an] ambulance is printed backward for mirrors. (0.35)
  - Cut in half sideways,[ an] apple shows a little star made of seeds. (0.32)
  - The name hippo comes from[ an] old word meaning river horse. (0.32)

#### response token `' acronym'`

- **L21-raw:**
  - Kids sing a[ rhyme] as they bounce up and down on the seesaw together. (0.57)
  - The name hippo comes from an old[ word] meaning river horse. (0.55)
  - Many sports teams pick the tiger as a[ mascot] because it seems brave. (0.54)
- **L21-pc64:**
  - The name hippo comes from an old[ word] meaning river horse. (0.26)
  - The first trampoline was inspired by the safety nets used by circus[ ac]robats. (0.26)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.25)
- **L27-pc64:**
  - Another[ name] for a sofa is a couch or a settee. (0.29)
  - Scoring in tennis uses odd[ words] like love, deuce, and advantage. (0.26)
  - The name ukulele[ is] often said to mean jumping flea in Hawaiian. (0.26)

#### response token `' that'`

- **L21-raw:**
  - Each wrist of a panda has a special bone[ that] works like a thumb. (0.76)
  - At science fairs, students show off a robot[ that] can sort colored blocks. (0.74)
  - An old Japanese tale tells of a peach[ that] held a tiny baby boy. (0.74)
- **L21-pc64:**
  - Each wrist of a panda has a special bone[ that] works like a thumb. (0.43)
  - A doll has a little face, soft hair, and clothes[ that] can be changed. (0.37)
  - Chopping an onion releases a gas[ that] makes people's eyes water. (0.35)
- **L27-pc64:**
  - The name ukule[le] is often said to mean jumping flea in Hawaiian. (0.32)
  - The name xylo[phone] comes from Greek words meaning wood and sound. (0.30)
  - The name ukulele is often said[ to] mean jumping flea in Hawaiian. (0.29)

#### response token `' starts'`

- **L21-raw:**
  - Parades often[ start] with a row of motorcycle riders honking happily. (0.68)
  - At the community pool, swimming lessons[ start] early on summer mornings. (0.65)
  - Each chess player[ starts] with sixteen pieces, including a king and a queen. (0.63)
- **L21-pc64:**
  - Parades often[ start] with a row of motorcycle riders honking happily. (0.48)
  - Many people[ start] a puzzle by finding all the straight edge pieces first. (0.46)
  - At the community pool, swimming lessons[ start] early on summer mornings. (0.45)
- **L27-pc64:**
  - Parades often[ start] with a row of motorcycle riders honking happily. (0.34)
  - Each chess player[ starts] with sixteen pieces, including a king and a queen. (0.28)
  - At the community pool, swimming lessons[ start] early on summer mornings. (0.27)

#### response token `' with'`

- **L21-raw:**
  - The name hippo comes[ from] an old word meaning river horse. (0.66)
  - The name xylophone comes[ from] Greek words meaning wood and sound. (0.66)
  - Young students often begin[ with] a tiny violin sized just for them. (0.66)
- **L21-pc64:**
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.35)
  - The name hippo comes[ from] an old word meaning river horse. (0.31)
  - The name xylophone comes[ from] Greek words meaning wood and sound. (0.30)
- **L27-pc64:**
  - Two curved openings shaped like the[ letter] f are cut into the violin top. (0.32)
  - The word on the front of an ambulance[ is] printed backward for mirrors. (0.24)
  - The word on the front of an ambulance is printed[ backward] for mirrors. (0.22)

#### response token `' "'`

- **L21-raw:**
  - Although people call it[ a] bear, the koala is really a marsupial. (0.65)
  - Another name for[ a] sofa is a couch or a settee. (0.64)
  - Many kids start music class with a simple plastic flute called[ a] recorder. (0.64)
- **L21-pc64:**
  - The name hippo comes from an old word[ meaning] river horse. (0.30)
  - The name xylophone comes from Greek words[ meaning] wood and sound. (0.28)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.28)
- **L27-pc64:**
  - Friends trade marbles at recess, swapping cat's[-]eyes for shiny steelies. (0.17)
  - Many children first learn the[ word] giraffe from a colorful alphabet book. (0.15)
  - At pick-your[-]own farms, visitors fill baskets with every ripe strawberry they find. (0.14)

#### response token `'D'`

- **L21-raw:**
  - The neck of a flamingo bends into a graceful[ S] shape. (0.58)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.56)
  - In picture books, the[ z]ebra is often drawn as a horse in pajamas. (0.56)
- **L21-pc64:**
  - The neck of a flamingo bends into a graceful[ S] shape. (0.32)
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.28)
  - The knight moves in a funny[ L] shape across the chess board. (0.28)
- **L27-pc64:**
  - Children[ d]rape a sheet over the table to build a cozy blanket fort. (0.42)
  - Pilots in the cockpit steer the airplane using many buttons and[ d]ials. (0.41)
  - A potato is lumpy and brown with little[ d]ents called eyes. (0.38)

#### response token `'"'`

- **L21-raw:**
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.63)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.59)
  - A basketball is orange and bumpy with thin black lines around[ it]. (0.57)
- **L21-pc64:**
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.34)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.28)
  - The neck of a flamingo bends into a graceful[ S] shape. (0.26)
- **L27-pc64:**
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.27)
  - The word karate means empty hand[,] since no tools are used. (0.19)
  - The neck of a flamingo bends into a graceful[ S] shape. (0.18)

#### response token `' and'`

- **L21-raw:**
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.73)
  - A carrot is long, pointed,[ and] bright orange with feathery green leaves. (0.72)
  - A rocket is tall and thin with a pointed nose[ and] fins. (0.72)
- **L21-pc64:**
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.24)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.21)
  - The name ukulele is often said[ to] mean jumping flea in Hawaiian. (0.21)
- **L27-pc64:**
  - The name ukule[le] is often said to mean jumping flea in Hawaiian. (0.30)
  - The name xylo[phone] comes from Greek words meaning wood and sound. (0.29)
  - The name hipp[o] comes from an old word meaning river horse. (0.27)

#### response token `' ends'`

- **L21-raw:**
  - Summer picnics often[ end] with strawberry shortcake and whipped cream. (0.61)
  - Players match the dots on the[ ends] of their dominoes to build a chain. (0.53)
  - Parades often[ start] with a row of motorcycle riders honking happily. (0.52)
- **L21-pc64:**
  - Summer picnics often[ end] with strawberry shortcake and whipped cream. (0.46)
  - The rising tide slowly washes the sandcastle away at the[ end] of the day. (0.35)
  - Ten white pins with red stripes stand at the[ end] of each bowling lane. (0.34)
- **L27-pc64:**
  - Summer picnics often[ end] with strawberry shortcake and whipped cream. (0.39)
  - The rising tide slowly washes the sandcastle away at the[ end] of the day. (0.25)
  - The flared brass[ end] of a trumpet is called the bell. (0.24)

#### response token `' with'`

- **L21-raw:**
  - In storybooks, a harp is often drawn[ with] angels on fluffy clouds. (0.56)
  - Kings once sat on a fancy chair called a throne decorated[ with] jewels. (0.55)
  - A bowling ball is heavy and shiny[ with] three finger holes. (0.55)
- **L21-pc64:**
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.22)
  - The name xylophone comes from Greek words[ meaning] wood and sound. (0.20)
  - The[ word] on the front of an ambulance is printed backward for mirrors. (0.20)
- **L27-pc64:**
  - Two curved openings shaped like the[ letter] f are cut into the violin top. (0.19)
  - The[ word] karate means empty hand, since no tools are used. (0.17)
  - The[ word] on the front of an ambulance is printed backward for mirrors. (0.17)

#### response token `' "'`

- **L21-raw:**
  - The name xylophone comes from Greek words meaning wood[ and] sound. (0.62)
  - Although people call it[ a] bear, the koala is really a marsupial. (0.60)
  - A chair has four legs,[ a] flat seat, and a back to lean against. (0.58)
- **L21-pc64:**
  - The name xylophone comes from Greek words meaning wood[ and] sound. (0.29)
  - Although people call it[ a] bear, the koala is really a marsupial. (0.20)
  - Scoring in tennis uses odd words like love, deuce[,] and advantage. (0.20)
- **L27-pc64:**
  - In Britain and many other countries, people call checkers dra[ught]s. (0.17)
  - Nim[ble] hands and a curious face help a monkey explore its world. (0.13)
  - Friends trade marbles at recess, swapping cat's[-]eyes for shiny steelies. (0.13)

#### response token `'K'`

- **L21-raw:**
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.61)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.60)
  - The name hippo comes from an old word meaning river[ horse]. (0.59)
- **L21-pc64:**
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.25)
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.24)
  - The word[ kar]ate means empty hand, since no tools are used. (0.22)
- **L27-pc64:**
  - Two curved openings shaped like the letter[ f] are cut into the violin top. (0.18)
  - Alphabet books often use the xylophone for the hard letter[ X]. (0.18)
  - Each chess player starts with sixteen pieces, including a[ king] and a queen. (0.16)

#### response token `'".\n'`

- **L21-raw:**
  - Guides ask everyone to whisper so the koala can keep sleeping peacefully[.] (0.51)
  - Scooping out the seeds lets a pumpkin be carved into a smiling face[.] (0.51)
  - Folding legs let the chair lie flat so it fits in a closet[.] (0.51)
- **L21-pc64:**
  - Kids sing a rhyme as they bounce up and down on the seesaw together[.] (0.14)
  - Breaststroke, back[stroke], butterfly, and freestyle are the four swimming strokes in races. (0.14)
  - Sliding the harmonica across the lips moves the music from low[ to] high. (0.13)
- **L27-pc64:**
  - Shaking the tambourine makes the little cymbals jingle all at once[.] (0.16)
  - [Around] the head of a male lion grows a thick, shaggy mane. (0.15)
  - [Around] the world, people gather in circles to play the drum together. (0.15)

#### response token `'2'`

- **L21-raw:**
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.44)
  - A carrot is long, pointed, and bright orange with feathery green leaves[.] (0.44)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.44)
- **L21-pc64:**
  - A yo-yo is[ two] round discs joined by a short axle in the middle. (0.18)
  - Before leaving the station, the train blows its loud horn[ twice]. (0.18)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.16)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.17)
  - The mother kangaroo carries her baby in a soft pouch on her[ belly]. (0.15)
  - Players bounce the ball while running, which basketball fans call drib[bling]. (0.14)

#### response token `'.'`

- **L21-raw:**
  - A cucumber is long and green with cool, pale flesh inside[.] (0.75)
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.74)
  - A van is a tall boxy vehicle with sliding doors on the side[.] (0.74)
- **L21-pc64:**
  - A cucumber is long and green with cool, pale flesh inside[.] (0.25)
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.24)
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.23)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way underwater[.] (0.21)
  - A cello is a large wooden string instrument with a deep, warm voice[.] (0.18)
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.18)

#### response token `' Think'`

- **L21-raw:**
  - Many people[ think] a robin is one of the first signs of spring. (0.61)
  - Scientists[ think] the stripes on a zebra may help keep biting flies away. (0.57)
  - The hump of a camel stores fat, not water as many people[ think]. (0.51)
- **L21-pc64:**
  - Many people[ think] a robin is one of the first signs of spring. (0.42)
  - Scientists[ think] the stripes on a zebra may help keep biting flies away. (0.38)
  - The hump of a camel stores fat, not water as many people[ think]. (0.35)
- **L27-pc64:**
  - Many people[ think] a robin is one of the first signs of spring. (0.34)
  - The hump of a camel stores fat, not water as many people[ think]. (0.31)
  - A helicopter has spinning blades on top[ instead] of wings. (0.23)

#### response token `' of'`

- **L21-raw:**
  - An old Japanese tale tells[ of] a peach that held a tiny baby boy. (0.71)
  - Another name[ for] a sofa is a couch or a settee. (0.64)
  - The first trampoline was inspired[ by] the safety nets used by circus acrobats. (0.64)
- **L21-pc64:**
  - An old Japanese tale tells[ of] a peach that held a tiny baby boy. (0.35)
  - The accordion is sometimes nicknamed the squeezebox because[ of] how it is played. (0.21)
  - The name xylophone comes[ from] Greek words meaning wood and sound. (0.21)
- **L27-pc64:**
  - In Britain and many other countries, people[ call] checkers draughts. (0.20)
  - Each wrist of a panda has a special bone that works[ like] a thumb. (0.18)
  - A submarine is long and round, shaped a bit[ like] a huge whale. (0.16)

#### response token `' it'`

- **L21-raw:**
  - Although people cook[ it] like a vegetable, a pumpkin is really a fruit. (0.62)
  - Freezing a grape turns[ it] into a tiny, icy summer treat. (0.60)
  - A tambourine player taps[ it] on a hip or knee to keep the beat. (0.60)
- **L21-pc64:**
  - Although people cook[ it] like a vegetable, a pumpkin is really a fruit. (0.26)
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.24)
  - A tambourine player taps[ it] on a hip or knee to keep the beat. (0.24)
- **L27-pc64:**
  - Each wrist of a panda has a special bone that[ works] like a thumb. (0.23)
  - A submarine is long and round, shaped a[ bit] like a huge whale. (0.22)
  - A submarine is long and round,[ shaped] a bit like a huge whale. (0.21)

#### response token `' as'`

- **L21-raw:**
  - In many stories, the owl is shown[ as] wise and wearing glasses. (0.72)
  - In picture books, the zebra is often drawn[ as] a horse in pajamas. (0.70)
  - An old Japanese tale tells[ of] a peach that held a tiny baby boy. (0.66)
- **L21-pc64:**
  - In many stories, the owl is shown[ as] wise and wearing glasses. (0.38)
  - In picture books, the zebra is often drawn[ as] a horse in pajamas. (0.32)
  - Each wrist of a panda has a special bone that works[ like] a thumb. (0.29)
- **L27-pc64:**
  - In many stories, the owl is shown[ as] wise and wearing glasses. (0.22)
  - In picture books, the zebra is often drawn[ as] a horse in pajamas. (0.21)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.19)

#### response token `' something'`

- **L21-raw:**
  - In cartoons,[ someone] always slips on a banana peel left on the floor. (0.67)
  - Handles at each end of the seesaw give riders[ something] to hold. (0.66)
  - School bands often need[ someone] to play the saxophone in the winter concert. (0.64)
- **L21-pc64:**
  - Handles at each end of the seesaw give riders[ something] to hold. (0.47)
  - In cartoons,[ someone] always slips on a banana peel left on the floor. (0.38)
  - At family parties,[ someone] often sits at the piano to lead a sing-along. (0.32)
- **L27-pc64:**
  - Handles at each end of the seesaw give riders[ something] to hold. (0.24)
  - In cartoons,[ someone] always slips on a banana peel left on the floor. (0.18)
  - The name xylophone comes from Greek[ words] meaning wood and sound. (0.16)

#### response token `' you'`

- **L21-raw:**
  - A water bed is filled with water and wobbles when[ you] lie down. (0.72)
  - The large paws of a tiger hide sharp claws that[ it] can pull back. (0.69)
  - Kids sing a rhyme as[ they] bounce up and down on the seesaw together. (0.66)
- **L21-pc64:**
  - A water bed is filled with water and wobbles when[ you] lie down. (0.36)
  - The large paws of a tiger hide sharp claws that[ it] can pull back. (0.34)
  - Landing softly on the trampoline mat springs[ you] right back up. (0.32)
- **L27-pc64:**
  - At pick-your-own farms, visitors fill baskets with every ripe strawberry[ they] find. (0.21)
  - The large paws of a tiger hide sharp claws that[ it] can pull back. (0.20)
  - In cartoons,[ someone] always slips on a banana peel left on the floor. (0.19)

#### response token `' might'`

- **L21-raw:**
  - Long before plastic, a doll[ might] be carved from wood or sewn from rags. (0.72)
  - A professional soccer player[ may] run several miles during one game. (0.67)
  - Party hosts[ sometimes] hollow out a pineapple to serve fruit salad inside. (0.64)
- **L21-pc64:**
  - Long before plastic, a doll[ might] be carved from wood or sewn from rags. (0.44)
  - A professional soccer player[ may] run several miles during one game. (0.32)
  - Road signs in Australia warn drivers that a kangaroo[ may] cross ahead. (0.26)
- **L27-pc64:**
  - Party hosts[ sometimes] hollow out a pineapple to serve fruit salad inside. (0.22)
  - Traveling players[ often] buy the cello its own seat on long flights. (0.20)
  - At family parties, someone[ often] sits at the piano to lead a sing-along. (0.20)

#### response token `' find'`

- **L21-raw:**
  - You can[ find] a rhino in grasslands and forests of Africa and southern Asia. (0.66)
  - Colored strings on a harp help players[ find] each note quickly. (0.62)
  - A submarine uses sound waves called sonar to[ find] its way underwater. (0.62)
- **L21-pc64:**
  - You can[ find] a rhino in grasslands and forests of Africa and southern Asia. (0.44)
  - At pick-your-own farms, visitors fill baskets with every ripe strawberry they[ find]. (0.42)
  - At weddings, soft harp music often plays as guests[ find] their seats. (0.37)
- **L27-pc64:**
  - Lost coins and crumbs often[ hide] between the sofa cushions for months. (0.20)
  - In party bags, a plastic whistle often[ comes] with stickers and candy. (0.19)
  - You can[ find] a rhino in grasslands and forests of Africa and southern Asia. (0.18)

#### response token `' in'`

- **L21-raw:**
  - You can find a rhino[ in] grasslands and forests of Africa and southern Asia. (0.78)
  - A cheerful hippo often appears as a character[ in] songs for young children. (0.78)
  - On a front porch[ in] the countryside, an old banjo plays a lively tune. (0.77)
- **L21-pc64:**
  - You can find a rhino[ in] grasslands and forests of Africa and southern Asia. (0.27)
  - A balance beam[ in] gymnastics is only about as wide as a hand. (0.25)
  - A forgotten potato[ in] the cupboard will start sprouting little shoots. (0.25)
- **L27-pc64:**
  - Rows of buttons and keys[ on] the accordion play the tune and chords. (0.22)
  - Bobbing for an apple[ in] a tub of water is a fun autumn game. (0.21)
  - Shiny keys[ on] the saxophone cover holes along its golden body. (0.19)

#### response token `' a'`

- **L21-raw:**
  - Like a tiny waiter in[ a] tuxedo, the penguin wears black and white. (0.85)
  - Friends groom each other, and a monkey will pick bits from[ a] friend's fur. (0.83)
  - In art class, every crayon is sorted by color in[ a] big bin. (0.82)
- **L21-pc64:**
  - Like a tiny waiter in[ a] tuxedo, the penguin wears black and white. (0.24)
  - Each slow stroke of the bow lets the cello hum like[ a] gentle giant. (0.21)
  - The name xylophone comes from Greek words meaning wood[ and] sound. (0.21)
- **L27-pc64:**
  - Rows of buttons and keys[ on] the accordion play the tune and chords. (0.24)
  - Bobbing for an apple in[ a] tub of water is a fun autumn game. (0.22)
  - In art class, every crayon is sorted by color in[ a] big bin. (0.22)

#### response token `' drawer'`

- **L21-raw:**
  - In many homes, a box of dominoes waits in the game[ cupboard]. (0.66)
  - Folding legs let the chair lie flat so it fits in a[ closet]. (0.65)
  - Kings once sat on a fancy[ chair] called a throne decorated with jewels. (0.65)
- **L21-pc64:**
  - A cloth bag with a[ draw]string keeps a set of marbles from rolling away. (0.25)
  - In Britain and many other countries, people call checkers[ dra]ughts. (0.24)
  - In many homes, a box of dominoes waits in the game[ cupboard]. (0.24)
- **L27-pc64:**
  - A folding scooter can be tucked under a[ desk] like a small bag. (0.25)
  - Folding legs let the chair lie flat so it fits in a[ closet]. (0.23)
  - In the library, every[ shelf] is packed with rows of colorful books. (0.22)

#### response token `'.\n'`

- **L21-raw:**
  - A strawberry is red and heart-shaped with tiny seeds on the outside[.] (0.49)
  - A giant panda has black patches around its eyes and a fluffy white body[.] (0.49)
  - An owl has big round eyes, soft feathers, and a hooked beak[.] (0.49)
- **L21-pc64:**
  - Bright green, red,[ and] blue feathers cover the parrot from beak to tail. (0.14)
  - Sliding the harmonica across the lips moves the music from low[ to] high. (0.14)
  - A camel has long legs, thick eyelashes, and one or two humps[.] (0.13)
- **L27-pc64:**
  - Little ones laugh as the monkey makes funny faces back at them[.] (0.14)
  - At the local gymnastics club[,] children tumble on spring floors after school. (0.13)
  - At the pet[ shop], a talking parrot greets customers from its perch. (0.13)

#### response token `'3'`

- **L21-raw:**
  - A shiny red apple has a short brown stem and a crisp skin[.] (0.42)
  - A koala has fluffy gray fur, round ears, and a big dark nose[.] (0.42)
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.41)
- **L21-pc64:**
  - Each team may touch the volleyball[ three] times before sending it back. (0.19)
  - A bowling ball is heavy and shiny with[ three] finger holes. (0.18)
  - A parrot uses its beak like a[ third] foot when it climbs. (0.17)
- **L27-pc64:**
  - A submarine uses sound waves called sonar to find its way[ underwater]. (0.16)
  - The mother kangaroo carries her baby in a soft pouch on her[ belly]. (0.15)
  - A basketball is orange and bumpy with thin black lines around it[.] (0.14)

#### response token `'.'`

- **L21-raw:**
  - A cucumber is long and green with cool, pale flesh inside[.] (0.75)
  - A toy robot has a boxy metal body, bright lights, and moving arms[.] (0.74)
  - A pumpkin is big, round, and orange with deep grooves down its sides[.] (0.74)
- **L21-pc64:**
  - In cold parts of Asia, a shaggy camel crosses rocky, windy plains[.] (0.22)
  - A cucumber is long and green with cool, pale flesh inside[.] (0.21)
  - Deep below the ocean waves, a submarine travels quietly through the dark[.] (0.21)
- **L27-pc64:**
  - Pale juicy segments fill the inside of a lemon like little wedges[.] (0.16)
  - On late-night city streets, a saxophone solo drifts from an open window[.] (0.16)
  - A grape is small, round, and smooth,[ and] it can be green or purple. (0.15)

#### response token `' Imagine'`

- **L21-raw:**
  - An old Japanese tale tells[ of] a peach that held a tiny baby boy. (0.61)
  - The picture on the box[ shows] what the finished puzzle will look like. (0.59)
  - In an old story[,] rubbing a magic lamp makes a friendly genie appear. (0.57)
- **L21-pc64:**
  - An old Japanese tale tells[ of] a peach that held a tiny baby boy. (0.23)
  - Some kids call broccoli little trees and[ pretend] to be giants eating a forest. (0.20)
  - In many stories, the owl is[ shown] as wise and wearing glasses. (0.18)
- **L27-pc64:**
  - A folding scooter can be tucked under a desk[ like] a small bag. (0.19)
  - Pale juicy segments fill the inside of a lemon[ like] little wedges. (0.17)
  - Many people start a puzzle[ by] finding all the straight edge pieces first. (0.17)

#### response token `' it'`

- **L21-raw:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.71)
  - The accordion is sometimes nicknamed the squeezebox because of how[ it] is played. (0.70)
  - Although people cook[ it] like a vegetable, a pumpkin is really a fruit. (0.69)
- **L21-pc64:**
  - A grape is small, round, and smooth, and[ it] can be green or purple. (0.35)
  - Although people cook[ it] like a vegetable, a pumpkin is really a fruit. (0.30)
  - The accordion is sometimes nicknamed the squeezebox because of how[ it] is played. (0.29)
- **L27-pc64:**
  - In many stories, the owl is[ shown] as wise and wearing glasses. (0.22)
  - Peeling a banana is easy, so[ it] makes a quick snack anywhere. (0.22)
  - Many stuffed toys are shaped like a panda because[ it] looks so cuddly. (0.21)

#### response token `' being'`

- **L21-raw:**
  - A grape is small, round, and smooth, and it can[ be] green or purple. (0.70)
  - In many stories, the owl[ is] shown as wise and wearing glasses. (0.70)
  - In many stories, the lion[ is] called the king of the jungle. (0.70)
- **L21-pc64:**
  - A grape is small, round, and smooth, and it can[ be] green or purple. (0.27)
  - Some kids call broccoli little trees and pretend to[ be] giants eating a forest. (0.24)
  - Scooping out the seeds lets a pumpkin[ be] carved into a smiling face. (0.23)
- **L27-pc64:**
  - In storybooks, a harp is[ often] drawn with angels on fluffy clouds. (0.25)
  - In storybooks, a harp[ is] often drawn with angels on fluffy clouds. (0.22)
  - The name ukulele is[ often] said to mean jumping flea in Hawaiian. (0.22)

#### response token `' used'`

- **L21-raw:**
  - Light rackets with thin strings are[ used] to hit the badminton birdie. (0.74)
  - Real feathers from geese are[ used] to make the best badminton shuttlecocks. (0.73)
  - The first trampoline was inspired by the safety nets[ used] by circus acrobats. (0.70)
- **L21-pc64:**
  - Real feathers from geese are[ used] to make the best badminton shuttlecocks. (0.49)
  - Light rackets with thin strings are[ used] to hit the badminton birdie. (0.47)
  - A seesaw works like a lever, the same simple machine[ used] in a crowbar. (0.46)
- **L27-pc64:**
  - Light rackets with thin strings are[ used] to hit the badminton birdie. (0.39)
  - Real feathers from geese are[ used] to make the best badminton shuttlecocks. (0.37)
  - The first trampoline was inspired by the safety nets[ used] by circus acrobats. (0.37)

#### response token `' to'`

- **L21-raw:**
  - Light rackets with thin strings are used[ to] hit the badminton birdie. (0.81)
  - Real feathers from geese are used[ to] make the best badminton shuttlecocks. (0.79)
  - A coach uses a whistle[ to] start and stop every drill. (0.78)
- **L21-pc64:**
  - Light rackets with thin strings are used[ to] hit the badminton birdie. (0.41)
  - Real feathers from geese are used[ to] make the best badminton shuttlecocks. (0.40)
  - A coach uses a whistle[ to] start and stop every drill. (0.35)
- **L27-pc64:**
  - A coach uses a whistle[ to] start and stop every drill. (0.23)
  - Scientists have taught a gorilla to use sign language[ to] share simple ideas. (0.22)
  - Light rackets with thin strings are used[ to] hit the badminton birdie. (0.20)

#### response token `' describe'`

- **L21-raw:**
  - The picture on the box[ shows] what the finished puzzle will look like. (0.67)
  - An old Japanese tale tells[ of] a peach that held a tiny baby boy. (0.66)
  - Another name[ for] a sofa is a couch or a settee. (0.65)
- **L21-pc64:**
  - The name hippo comes from an old word[ meaning] river horse. (0.26)
  - The name ukulele is often said to[ mean] jumping flea in Hawaiian. (0.25)
  - Over busy highways, a news helicopter hovers to report[ on] traffic below. (0.25)
- **L27-pc64:**
  - A long tail[ of] ribbons trails behind the kite to keep it steady. (0.17)
  - Everyone gathers around the table to share meals and talk[ about] the day. (0.17)
  - Scientists have taught a gorilla to use sign language to[ share] simple ideas. (0.17)

