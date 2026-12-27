# Retrieval quality (retrieval_v1)

Does search return the passage that answers the question? A question counts as answered in
the top k if one of the first k chunks contains the labelled quote. The model is shown about 3
chunks per search, so recall@3 is the number that matters most.

Corpus: 21 public documents (MCP specification, OWASP LLM Top 10, six papers), 620 chunks of 1200 characters.

## Test questions (report these): 82

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|
| Gemini embeddings, cosine (the app's search before hybrid) | 0.463 | 0.720 | 0.780 | 0.878 | 0.604 |
| keyword search (BM25) | 0.585 | 0.744 | 0.805 | 0.866 | 0.681 |
| both, combined by reciprocal rank fusion (what the app uses) | 0.573 | 0.805 | 0.841 | 0.939 | 0.701 |

- Recall@3, bm25 minus dense: +0.024 (95% bootstrap interval -0.098 to +0.159)
- Recall@3, hybrid minus dense: +0.085 (95% bootstrap interval -0.024 to +0.195)

## Development questions (for tuning): 21

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|
| Gemini embeddings, cosine (the app's search before hybrid) | 0.429 | 0.762 | 0.810 | 0.905 | 0.622 |
| keyword search (BM25) | 0.381 | 0.762 | 0.857 | 0.905 | 0.562 |
| both, combined by reciprocal rank fusion (what the app uses) | 0.619 | 0.857 | 0.857 | 0.905 | 0.728 |

- Recall@3, bm25 minus dense: +0.000 (95% bootstrap interval -0.190 to +0.190)
- Recall@3, hybrid minus dense: +0.095 (95% bootstrap interval +0.000 to +0.238)

## Rank of the first relevant chunk

| Case | Split | Question | dense | bm25 | hybrid |
|---|---|---|---|---|---|
| r1-01 | dev | What does an MCP client have to do to be told when a resource changes? | 1 | 20 | 3 |
| r1-02 | test | Why should access tokens expire quickly in MCP authorization? | 7 | 1 | 2 |
| r1-03 | test | Can a host trust what an MCP tool says about its own behaviour? | 1 | 6 | 1 |
| r1-04 | dev | Which MCP feature lets a server ask the user for more details? | 2 | 1 | 1 |
| r1-05 | test | What must an MCP proxy remember so that one client's approval is not reused for another? | 1 | 8 | 6 |
| r1-06 | test | How could a hostile MCP server make a client send requests to internal network addresses? | 1 | 1 | 1 |
| r1-07 | dev | Why is writing your own IP address checker a bad idea? | 2 | 3 | 1 |
| r1-08 | test | What can go wrong if a client opens a sign-in link that starts with javascript: ? | 1 | 2 | 1 |
| r1-09 | test | When is plain http acceptable for OAuth addresses in MCP? | 2 | 2 | 1 |
| r1-10 | dev | Which JSON-RPC method runs a tool? | 1 | 3 | 1 |
| r1-11 | test | How should an MCP tool report a badly formatted date so the model can fix it? | 2 | 4 | 1 |
| r1-12 | test | What input schema should a tool without any arguments declare? | 3 | 7 | 2 |
| r1-13 | dev | What should a server answer when a state handle is no longer valid? | 2 | 3 | 2 |
| r1-14 | test | How does the RAG Triad help to spot malicious answers? | 6 | 5 | 3 |
| r1-15 | test | Which attack hides pieces of a malicious prompt in a CV? | 2 | 33 | 8 |
| r1-16 | dev | What did the Proof Pudding attack demonstrate? | >50 | 4 | 14 |
| r1-17 | test | Which kind of encryption lets you compute on data while it stays confidential? | 13 | 1 | 1 |
| r1-18 | test | How did PoisonGPT get past Hugging Face's safety checks? | 1 | 3 | 1 |
| r1-19 | dev | How can I check that a downloaded model was not tampered with if its origin is unclear? | 6 | >50 | 15 |
| r1-20 | test | How can a new privacy policy lead to a model memorizing private data? | 1 | 1 | 1 |
| r1-21 | test | What does it mean for a model to become a sleeper agent? | 1 | 1 | 1 |
| r1-22 | dev | How can people accidentally put company secrets into a model's later answers? | 7 | 3 | 3 |
| r1-23 | test | Why is it dangerous when a coding assistant suggests libraries that do not exist? | 1 | 1 | 1 |
| r1-24 | test | What happens if model output is passed straight to exec or eval? | 1 | 1 | 1 |
| r1-25 | dev | Should the language model itself decide whether an action is permitted? | 49 | 4 | 8 |
| r1-26 | test | How do I stop an assistant from publishing posts that nobody has checked? | 1 | 37 | 4 |
| r1-27 | test | Where should API keys go instead of the system prompt? | 4 | 1 | 2 |
| r1-28 | dev | What can leak when several customers share one vector database? | 1 | 2 | 1 |
| r1-29 | test | Which airline was taken to court because of its chatbot? | 2 | 1 | 2 |
| r1-30 | test | What is a denial of wallet attack? | 1 | 2 | 1 |
| r1-31 | dev | How could an attacker learn a private number by counting image downloads from their web server? | 1 | 1 | 1 |
| r1-32 | test | How many AgentDojo attacks were run against CaMeL in total? | 1 | 1 | 1 |
| r1-33 | test | Why does the clock-based side channel not work against CaMeL? | 3 | 1 | 1 |
| r1-34 | dev | Which classic software security ideas inspired CaMeL? | 2 | 3 | 1 |
| r1-35 | test | How can a passport number be kept away from untrusted tools? | 4 | 1 | 1 |
| r1-36 | test | How does the CaMeL interpreter treat loops and if statements in strict mode? | 1 | 1 | 1 |
| r1-37 | dev | What is the rogue user threat scenario? | 1 | 1 | 1 |
| r1-38 | test | How does BERTScore compare a generated answer with a reference answer? | 1 | 1 | 1 |
| r1-39 | test | How many people labelled the WikiEval questions? | 1 | 5 | 1 |
| r1-40 | dev | Which three aspects should automatic evaluation of a RAG system cover? | 2 | 1 | 2 |
| r1-41 | test | How much fine-tuning data was enough for ReAct to beat the other methods? | 2 | 1 | 2 |
| r1-42 | test | Why did the agent without reasoning fail to clean the knife? | 7 | 3 | 6 |
| r1-43 | dev | Which is older, Arthur's Magazine or First for Women? | 2 | 1 | 1 |
| r1-44 | test | Which character did Nikolaj Coster-Waldau play in an HBO series? | 2 | 1 | 1 |
| r1-45 | test | What batch size was used to fine-tune ReAct on HotpotQA? | 21 | 1 | 7 |
| r1-46 | dev | Which kinds of functions are hard to check with input and output examples? | 4 | 2 | 1 |
| r1-47 | test | How much better did Reflexion do on AlfWorld than the baselines? | 2 | 1 | 1 |
| r1-48 | test | How does Reflexion score attempts at decision-making tasks? | 4 | 2 | 1 |
| r1-49 | dev | How does Reflexion turn a pass or fail signal into something useful for the next attempt? | 1 | 1 | 1 |
| r1-50 | test | What does the ISREL token tell you? | 6 | 40 | 11 |
| r1-51 | test | How does main memory differ from storage? | 2 | 1 | 2 |
| r1-52 | dev | When does Self-RAG decide to fetch documents while generating? | 1 | 2 | 1 |
| r1-53 | test | Why does Self-RAG not need a critic model running during training? | 3 | 2 | 1 |
| r1-54 | test | Is Self-RAG better than ChatGPT at citing sources? | 1 | 1 | 1 |
| r1-55 | dev | What does a usefulness score of 5 stand for? | 2 | 7 | 2 |
| r1-56 | test | When is an output labelled as fully supported? | 14 | 1 | 5 |
| r1-57 | test | Does simply warning GPT-3.5 about prompt injection help? | 2 | 1 | 2 |
| r1-58 | dev | How could an attacker get around datamarking that relies on whitespace? | 1 | 1 | 1 |
| r1-59 | test | Why generate a new random marking token for every request? | 1 | 1 | 1 |
| r1-60 | test | What are the three forms of spotlighting? | 2 | 1 | 1 |
| r1-61 | dev | Which spotlighting method is recommended for strong models such as GPT-4? | 1 | 1 | 1 |
| r1-62 | test | Which CVE affected an email assistant that uses a language model? | 19 | 1 | 3 |
| r1-63 | test | Does an MCP server get to see the whole chat history? | 1 | 2 | 1 |
| r1-64 | test | What can attackers do with stolen authorization codes when an MCP server sits in front of another API? | 2 | 2 | 2 |
| r1-65 | test | Which redirect addresses are allowed for MCP sign-in? | 1 | 1 | 1 |
| r1-66 | test | Which MCP extension shows charts and forms inside a conversation? | 1 | 1 | 1 |
| r1-67 | test | Why is it bad to request every permission scope up front? | 1 | 1 | 1 |
| r1-68 | test | Does a client metadata document prove which program on my computer receives the sign-in code? | 5 | 1 | 2 |
| r1-69 | test | Are direct stdio connections affected by the attack that steals the local proxy's token? | 1 | 1 | 1 |
| r1-70 | test | When should an MCP proxy save the OAuth state value? | 1 | 1 | 1 |
| r1-71 | test | Can a client reuse the same request id when it retries a tool call with the user's input? | 1 | 21 | 6 |
| r1-72 | test | How can a load balancer route MCP tool calls without reading the request body? | 1 | 1 | 1 |
| r1-73 | test | How should an MCP server keep track of a shopping cart across tool calls? | 1 | 1 | 1 |
| r1-74 | test | Is there a guaranteed way to stop prompt injection? | 3 | 2 | 1 |
| r1-75 | test | What does it take to keep jailbreaks from working over time? | 1 | >50 | 6 |
| r1-76 | test | Do models that run on phones and other devices add supply chain risk? | 1 | 1 | 1 |
| r1-77 | test | What should I check about a company before using its models or data? | 11 | >50 | 27 |
| r1-78 | test | Which signal during training can reveal poisoned data? | 3 | 9 | 3 |
| r1-79 | test | How do I safely use model output in a database query? | 1 | 4 | 1 |
| r1-80 | test | What is a safer choice than giving an assistant a shell command just to save a file? | 9 | 1 | 2 |
| r1-81 | test | What are the three root causes of excessive agency? | 1 | 2 | 1 |
| r1-82 | test | Can I rely on the system prompt staying secret? | 1 | 1 | 1 |
| r1-83 | test | Can adding retrieval make a chatbot less empathetic? | 1 | 1 | 1 |
| r1-84 | test | What happened to the company whose medical chatbot gave poor advice? | 11 | 1 | 3 |
| r1-85 | test | How can someone copy a model by training another one on its answers? | 1 | 22 | 1 |
| r1-86 | test | Can CaMeL's planning model read the values that tools return? | 50 | 15 | 22 |
| r1-87 | test | What makes CaMeL's security policies trigger less often? | 2 | 1 | 2 |
| r1-88 | test | What steps does CaMeL's example of sending Bob a document break down into? | 10 | 1 | 3 |
| r1-89 | test | Why can't perplexity be used to evaluate RAG systems built on ChatGPT? | 1 | 1 | 1 |
| r1-90 | test | How does BARTScore judge whether a text is factual? | 2 | 2 | 1 |
| r1-91 | test | What kind of questions are in HotpotQA? | 40 | >50 | >50 |
| r1-92 | test | Did adding more examples to the ReAct prompt help? | 22 | 9 | 9 |
| r1-93 | test | Do ReAct's thoughts change anything in the environment? | 1 | 27 | 10 |
| r1-94 | test | Why is common sense useful in the ALFWorld household game? | 1 | 1 | 1 |
| r1-95 | test | On how many AlfWorld tasks was Reflexion tested? | 3 | 1 | 1 |
| r1-96 | test | How should the first line of code be indented in Reflexion's programming prompt? | 1 | 1 | 1 |
| r1-97 | test | What happens to fluency when Self-RAG puts more weight on evidence support? | 3 | 1 | 2 |
| r1-98 | test | What output length limit was used for the baselines on ASQA? | 7 | 1 | 2 |
| r1-99 | test | What are word embeddings? | 1 | 1 | 1 |
| r1-100 | test | Are the retrieved passages included in the loss when training the Self-RAG generator? | 6 | 4 | 4 |
| r1-101 | test | How much do special delimiters lower the attack success rate? | 3 | 3 | 2 |
| r1-102 | test | Does datamarking make the model worse at its normal tasks? | 4 | 1 | 1 |
| r1-103 | test | Which word shows that an attack worked in the spotlighting tests? | 39 | 32 | 28 |

## Limitations

- The questions were written by an AI assistant from randomly sampled passages, not collected from users.
- A small set: intervals are wide, so small differences between methods are not evidence.
- Labels started as one passage per question. Unlabelled top-3 results of all methods were then reviewed
  together for every question some method missed, and 23 questions gained further valid passages. Other
  passages that answer a question may still be unlabelled and count as misses.
- This measures search alone, not the final answer.
