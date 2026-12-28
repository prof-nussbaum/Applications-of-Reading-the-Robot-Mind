# Related work for the neuralese experiments

Entries 1–10 were checked on 2026-12-16 against their arXiv or ACL Anthology pages (title, authors, identifier). Entries 11–12 were checked on 2026-12-19 against the LessWrong post and arXiv:2303.08112. Entry 13 was checked on 2026-12-28 against the LessWrong post text. Quotes are short and come from the abstract or page. Anything we could not confirm is left out.

## Closest to our design: a model that knows a secret word and hints without saying it
1. **Cywiński, B., Ryd, E., Rajamanoharan, S., Nanda, N. (2025).** *Towards eliciting latent knowledge from LLMs with mechanistic interpretability.* arXiv:2505.14352 (ICML 2025 Actionable Interpretability workshop).
   - They train a "Taboo" model that describes a secret word without stating it, then recover the word with logit lens and sparse autoencoders.
   - **How we differ:** their secret is fine-tuned into the weights; ours is a code table in the prompt. Logit lens reads the next-token guess; RTRM shows closest library left fragments.
2. **Cywiński, B., Ryd, E., Wang, R., Rajamanoharan, S., Nanda, N., Conmy, A., Marks, S. (2025).** *Eliciting Secret Knowledge from Language Models.* arXiv:2510.01070.
   - A public benchmark of secret-keeping models. Its premise: a model must internally represent its secret knowledge to act on it.
13. **Arora, S. (2026).** *A model denied knowing the answer, but its activations seem to disagree.* Blog post, LessWrong, 26 December 2026, https://www.lesswrong.com/posts/nca3MpzbfHepfrmCd (checked 2026-12-28).
   - Llama-3.3-70B, given a story with a motive to hide, said "I don't know" on 97–99% of trivia questions it answered correctly elsewhere, versus 7.7% with no story. A trained probe on activations separated known from unknown denials (AUROC 0.88 on held-out questions), and removing a learned "hiding" direction restored some answers; a refined direction raised correct answers on known questions from 41.7% to 72.9% in one test.
   - **How it differs from ours:** a trained probe and steering direction, one model, whether the model knows; ours reads which word a secret code means, with no training, a frozen plain-sentence library, and true/scrambled/none controls. The author reports that on Qwen2.5-72B neither the probe result nor the steering replicated.

## "How tall is a 684?" is a two-hop question
3. **Yang, S., Gribovskaya, E., Kassner, N., Geva, M., Riedel, S. (2024).** *Do Large Language Models Latently Perform Multi-Hop Reasoning?* arXiv:2402.16837.
   - Prompts like "The mother of the singer of 'Superstition' is". Here: code → hidden word (bridge) → attribute.
4. **Biran, E., Gottesman, D., Yang, S., Geva, M., Globerson, A. (2024).** *Hopping Too Late: Exploring the Limitations of Large Language Models on Multi-Hop Queries.* arXiv:2406.12775.
   - The abstract reports that "the bridge entity is resolved in the early layers of the model", with the second hop solved later.
   - **Design consequence:** read the code token itself across many layers, early and middle as well as late, not only the last token.

## Reading words before they are said
5. **Pal, K., Sun, J., Yuan, A., Wallace, B. C., Bau, D. (2023).** *Future Lens: Anticipating Subsequent Tokens from a Single Hidden State.* CoNLL 2023; arXiv:2311.04897.
   - A single hidden state predicts tokens several positions ahead (over 48% at some layers, GPT-J-6B). This is the precedent for our "bird" at " animal" lead.
6. **Ghandeharioun, A., Caciularu, A., Pearce, A., Dixon, L., Geva, M. (2024).** *Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models.* ICML 2024; arXiv:2401.06102.
   - Uses the model itself to put a hidden state into words. An alternative readout to compare against.

## Where the word "neuralese" comes from, and why it matters now
7. **Andreas, J., Dragan, A., Klein, D. (2017).** *Translating Neuralese.* ACL 2017, pp. 232–242 (P17-1022); arXiv:1704.06960.
   - Translates agents' message vectors into natural language.
8. **Hao, S., Sukhbaatar, S., Su, D., Li, X., Hu, Z., Weston, J., Tian, Y. (2024).** *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut). arXiv:2412.06769.
   - The last hidden state is fed back as the next input: reasoning passed as vectors, not words.

## Hidden messages in text (steganography) and how they are detected today
9. **Zolkowski, A., Nishimura-Gasparian, K., McCarthy, R., Zimmermann, R. S., Lindner, D. (2025).** *Early Signs of Steganographic Capabilities in Frontier LLMs.* arXiv:2507.02737.
10. **Anwar, U., Piskorz, J., Baek, D. D., Africa, D., Weatherall, J., Tegmark, M., Schroeder de Witt, C., van der Schaar, M., Krueger, D. (2026).** *A Decision-Theoretic Formalisation of Steganography With Applications to LLM Monitoring.* arXiv:2602.23163.
    - Notes that current detection relies on informal heuristics, such as whether reasoning looks illegible or suspicious to another LLM.

## Methods we use or compare against
11. **nostalgebraist (2020).** *interpreting GPT: the logit lens.* Blog post, LessWrong / AI Alignment Forum, https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru (checked 2026-12-19).
   - Origin of the name "logit lens": apply the model's final unembedding to an intermediate layer's state and read the resulting next-token distribution. Cited as the origin by entries 1, 2, 5 and 12 (rechecked in their texts, 2026-12-19).
   - **How we use it** (`PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt`): saved state at the code token → Llama's final RMSNorm → tied unembedding (`tie_word_embeddings: true` in the unsloth mirror's config) → top five next-token pieces, at layers 7/14/21/27. Untrained, so this is the plain logit lens adapted to Llama's final RMSNorm, not the tuned lens.
   - **How RTRM differs:** the lens asks "which token would come next from this state?"; RTRM asks "which library token states, in their left contexts, are closest to this state?"
12. **Belrose, N., Ostrovsky, I., McKinney, L., Furman, Z., Smith, L., Halawi, D., Biderman, S., Steinhardt, J. (2023).** *Eliciting Latent Predictions from Transformers with the Tuned Lens.* arXiv:2303.08112 (checked 2026-12-19).
   - Trains an affine probe per layer; calls the logit lens "often brittle". We did not run the tuned lens; it is a fair next comparison.
