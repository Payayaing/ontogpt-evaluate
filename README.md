# ontogpt-evaluate
This repository concerns all resources that participated in the study `Evaluating the Performance of Open-Source Large Language Models for Ontology-Guided Information Extraction with OntoGPT`.<br>
OntoGPT implements the Structured Prompt Interrogation and Recursive Extraction of Semantics (SPIRES) methodology proposed by Caufield et al. in 2024, where a large language model recursively extracts relationships defined by a schema (ontology) from unstructured text in order to assist with knowledge graph (KG) construction. However, existing evaluations primarily consider proprietary GPT-based models. OntoGPT includes an evaluation suite; however, all offered suites are within the biomedical field, and thus do not offer a full evaluation of a LLM's capabilities.<br>
We instead turn to Text2KGBench, published by Mihindukulasooriya et al. in 2023, which provides a benchmark dataset in order to evaluate the capabilities of large language models to generate KGs from natural language text guided by an ontology. Text2KGBench provides two dataset components: `WikiData-TekGen` with 10 ontologies and 13,474 test sentences, and `DBpedia-WebNLG` with 19 ontologies and 4,860 test sentences. This study uses the `WikiData-TekGen` component as it includes more universally applicable knowledge domains. Furthermore, this dataset includes a list of manually verified sentences. This study exclusively uses the test sentences defined as manually verified.<br>
<br>
The structure of this repository is as the following.
- `dataset`: Contains the dataset used in this study as well as the manually converted ontologies.
   - `ground_truth`: Contains the ID, text data, and ground truth triples of each sentence from each knowledge domain as separate JSONL files.
   - `ontologies`: Contains the manually converted schemas that were originally defined in the WikiData-TekGen ontologies. As the original ontologies are incompatible with OntoGPT, they were converted to LinkML YAML schemas.
   - `test`: Contains the ID and text data of each sentence from each knowledge domain as separate JSONL files.
- `evaluation_results`: Contains the raw evaluation results such as precision, recall, and F1 scores for each class for each model. Also includes a results visualisation Tableau workbook which was used to create graphs presented in the study.
- `ontogpt_changes`: Contains a slightly modified version of the original SPIRESEngine found within [this repository][ontogpt-link]. The original file had issues parsing returned extracted triples from LLMs due to inconsistent delimiters and line breaks, resulting in errors or the loss of previously extracted information. This parser was modified to normalise returned triples to be compatible with OntoGPT's parser. The modifications do not intentionally alter the semantic contents of the responses returned by the LLM.
- `predictions`: Contains per model predicted triples for all samples sent in each knowledge domain.
- `wikidata_tekgen`: Contains the original WikiData-TekGen dataset found within [this repository][text2kgbench-link].
- `evaluate_results.py`: Python script that takes in each model's predictions and outputs quantitative metrics such as precision, recall, F1 score, successful extraction rate, total elapsed time of each experiment, and others.
- `extract_sentences.py`: Python script that extracts the manually verified test sentences from each class and stores them in a separate file.
- `perform_spires_extraction.py`: Python script that iterates through each class of a specified model, deploys the SPIRESEngine to extract triples from selected samples, and stores the predictions in a separate file. 

[ontogpt-link]: https://github.com/monarch-initiative/ontogpt
[text2kgbench-link]: https://github.com/cenguix/Text2KGBench
