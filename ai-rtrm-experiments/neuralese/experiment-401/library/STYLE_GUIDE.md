# E1 sentence library: style guide, draft topic list, two worked samples

**Status:** v0.2 AGREED (referee draft R-052, Francis review F-053, 2026-12-12). Paul has delegated decisions on this line to Francis and the referee until a publication draft. Nothing is frozen.
**Why it matters:** the library is what RTRM can "say". If it is uneven, the readout's result is uneven too, for reasons that have nothing to do with meaning. Everything below aims to make every topic equally findable *before* any receiver is trained.

## 1. Rules for every sentence

| Rule | Why |
|---|---|
| 10 sentences per topic: 2 per facet (looks; where found; what it does; a kid-level fact; how people meet it) | Same coverage for every topic; no topic gets an easier, more distinctive set |
| 10 to 14 words | Best-position scoring favours long sentences; equal lengths remove that edge |
| The topic word appears exactly once, never as the first word, and not as the last word | Same opportunity for every topic; avoids position effects |
| Singular form preferred ("zebra", not "zebras"); one form per topic across its 10 sentences | Word pieces stay the same for the checker and the readout |
| No other topic name from the 96, nor from the practice list | Otherwise a sentence counts for two topics |
| No digits, brands, people's names or places named after people | Rare tokens become accidental magnets |
| True, simple and kid-friendly; nothing scary, violent or sad | Paul's standing rule |
| Must not resemble a training line ("Message:", "It means", "Say … in code") | Prevents matching on form instead of meaning |
| Varied sentence openings; no template copied across topics | Templates create shared shapes that the readout can lock onto |

## 2. Draft topic list (96 = 6 groups × 16)

Each group gives natural **near decoys** (lion vs tiger, violin vs cello). Groups give **far decoys** (lion vs trumpet).

| Group | Topics |
|---|---|
| Zoo animals | zebra, giraffe, elephant, lion, penguin, kangaroo, panda, flamingo, hippo, camel, tiger, koala, monkey, ostrich, rhino, gorilla |
| Vehicles | bus, train, bicycle, truck, boat, airplane, helicopter, tractor, scooter, taxi, ambulance, submarine, rocket, canoe, motorcycle, van |
| Musical instruments | piano, guitar, violin, drum, trumpet, flute, harp, cello, banjo, tuba, xylophone, harmonica, accordion, saxophone, ukulele, tambourine |
| Fruits and vegetables | apple, banana, carrot, strawberry, pineapple, broccoli, watermelon, potato, grape, pumpkin, lemon, cucumber, cherry, onion, peach, corn |
| Sports | soccer, basketball, tennis, baseball, swimming, skiing, hockey, golf, volleyball, surfing, bowling, skating, archery, karate, gymnastics, badminton |
| Toys and games | kite, balloon, puzzle, marbles, doll, robot, yo-yo, dominoes, crayon, chess, trampoline, seesaw, whistle, sandcastle, pinwheel, checkers |

**Practice library (tuning only; never scored):** furniture (chair, table, sofa, lamp, bed, shelf) and birds (owl, parrot, eagle, robin, duck, swan). Same rules, 10 sentences each.

**Why colours are not topics, although Paul suggested them:** colour words appear naturally in descriptions of almost everything ("black and white stripes", "bright yellow bus"). As topics, they would break the no-cross-mention rule everywhere. They suit E3 better, as *attributes* ("red bus").

**Known cross-mention risks for the checker:** monkey/banana, school bus/yellow, tractor/farm, rocket/robot, skateboard (deliberately left out because it is both a toy and a vehicle), bicycle/cycling (cycling left out).

## 3. Process

1. **Referee** drafts all 96 topics plus the practice set and the reserve name list (12 coded items held out of the library; see PROTOCOL.md section 2). Agreed F-053.
2. **Francis** writes `check_library.py`, which checks:
   - word counts;
   - topic-word count and position;
   - word-piece count of each topic name;
   - cross-mentions against the 96 and the practice list;
   - near-duplicates (e.g. high word overlap between two sentences);
   - resemblance to training lines;
   - and prints a per-topic summary.

   It must report 0 problems before freezing.
   Checker conventions (ratified F-054, matching how batches 1-2 were
   drafted): word count is whitespace tokens, a possessive counts as one
   word; cross-mention means the exact topic word or a plural variant,
   plus prefix match for topics of 4+ letters ("corners" hits "corn";
   "busy" does not hit "bus" -- different GPT-2 tokens). Function-word
   openings ("at the", "in the", "on the") are allowed, at most 2 per
   topic; a content-word opening shared by 4+ topics is a problem.
   Sentence GPT-2 piece lengths are reported, since best-position
   scoring favours long sentences even when word counts pass.
3. **Magnet test (both):** run the *untrained* GPT-2 readout (the paper's preprocessing) with every library sentence in turn as a probe. List topics that attract more than their share of top hits. Reword those topics, then re-run. No trained receiver is involved, so this cannot leak the answer.
4. **Freeze:** write the SHA-256 of `library.jsonl` into the lock. Only then does a seeded script choose the 48 coded topics and the 12 held out, using a seed different from the code-assignment and training seeds.

## 4. Worked sample 1: zebra

| Facet | Sentence | Words |
|---|---|---|
| Looks | On the savanna, a zebra shows off its striped black and white coat. | 13 |
| Looks | No two animals share the same stripes, and each zebra has its own pattern. | 14 |
| Where found | Large herds of zebra roam across the open grasslands of eastern Africa. | 12 |
| Where found | At the zoo, the zebra lives in a wide sandy yard with shade. | 13 |
| What it does | All day long the zebra nibbles grass and keeps an eye out for danger. | 14 |
| What it does | When it senses trouble, a zebra kicks hard and runs away in zigzags. | 13 |
| Kid-level fact | A baby zebra can stand up and walk within an hour of being born. | 14 |
| Kid-level fact | Scientists think the stripes on a zebra may help keep biting flies away. | 13 |
| How people meet it | Children at the zoo love to watch the zebra trot along the fence. | 13 |
| How people meet it | In picture books, the zebra is often drawn as a horse in pajamas. | 13 |

## 5. Worked sample 2: bus

| Facet | Sentence | Words |
|---|---|---|
| Looks | A school bus is long and painted bright yellow with black stripes. | 12 |
| Looks | Inside the bus, rows of padded seats face the front toward the driver. | 13 |
| Where found | In the city, a bus stops at shelters where people wait in line. | 13 |
| Where found | Each morning the bus travels along country roads to collect students for class. | 13 |
| What it does | The driver opens the doors so the bus can let passengers climb aboard. | 13 |
| What it does | A city bus follows the same route many times every single day. | 12 |
| Kid-level fact | A double-decker bus has a second floor of seats up a short staircase. | 13 |
| Kid-level fact | Some new kinds of bus run quietly on electric batteries instead of fuel. | 13 |
| How people meet it | Many families ride the bus to get to work, school, and the library. | 13 |
| How people meet it | On a field trip, the whole class sings songs while the bus rolls along. | 14 |

## 6. Open questions

- **Decided (F-053):** 10 sentences per topic; stability of mean-of-top-3 checked in the magnet test (split-half), not by adding sentences.
- **Decided (F-053):** magnet test uses the paper preprocessing; library-only pool primary (matches scored pool), Wikipedia-augmented as secondary sensitivity.
- **Decided (F-053):** topic list as above; colours out of E1, to E3 as attributes; referee drafts, Francis checks, both review.
