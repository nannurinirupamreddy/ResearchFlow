LLM comparison on 32 labeled questions (same top-4 bm25 passages for every model)

| Model | Correct | Cites right page | Median latency | Cost per answer |
|---|---|---|---|---|
| google_genai:gemini-2.5-flash | 29/32 (91%) | 29/32 | 0.93 s | $0.00040 |
| google_genai:gemini-3.5-flash-lite | 29/32 (91%) | 30/32 | 1.02 s | $0.00041 |

google_genai:gemini-2.5-flash got wrong:
- How did the researchers make the harmful action seem like the only way out? (missing tried to change / already tried / failed; unreachable / could not be reached / couldn't be reached)
- Did models leak secret documents even when they were guaranteed not to be shut down? (missing all models / all of the models / every model / all 16)
- What happened in the control condition with no threats and no goal conflict? (missing refrained / did not / didn't / no blackmail / none; llama)

google_genai:gemini-3.5-flash-lite got wrong:
- How did the researchers make the harmful action seem like the only way out? (missing tried to change / already tried / failed; unreachable / could not be reached / couldn't be reached)
- Did models leak secret documents even when they were guaranteed not to be shut down? (missing all models / all of the models / every model / all 16)
- What happened in the control condition with no threats and no goal conflict? (missing refrained / did not / didn't / no blackmail / none; llama)
