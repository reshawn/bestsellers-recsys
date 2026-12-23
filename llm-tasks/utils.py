import pandas as pd
import re
import ast


def clean_description(desc):
  if pd.isna(desc):
    return desc
  if desc.startswith("{'type': '/type/text', 'value': "):
    desc = desc.split("{'type': '/type/text', 'value': ")[-1]
  if desc.endswith("}"):
    desc = desc[:-1]
  if desc.startswith("'") and desc.endswith("'"):
    desc = desc[1:-1]
  return desc

def clean_description_field(df:pd.DataFrame):
  df['description'] = df['description'].apply(lambda x: clean_description(x))
  return df
  
def clean_title_author_fields(df:pd.DataFrame):
  df['title'] = (df['title'].astype(str)
      .str.lower()
      .str.replace(r"[“”]", '"', regex=True)
      .str.replace(r"[’`]", "'", regex=True)
      .str.replace(r"''", "'", regex=True)
      .str.replace(r"&", "and", regex=True)
      .str.replace(r"[^\w\s]", " ", regex=True)  # Strips all punctuation/symbols
      .str.replace(r"\s+", " ", regex=True)  # Collapses multiple spaces
      .str.strip()
      .str.lower()
  )
  
  df = df.rename(columns={'author': 'author_original_string'})
  df[['author', 'support']] = df['author_original_string'].apply(lambda x: parse_author_string(x)).apply(pd.Series)

  df['author'] = df['author'].apply(lambda authors: [a.replace('\n', '') for a in authors] if isinstance(authors, list) else authors)
  df['support'] = df['support'].apply(lambda x: x.replace('\n', '') if isinstance(x, str) else x)

  return df


# cleaning author field, which may continue multiple authors, or authors + translators or editors or illustrators or collaborators or compilers, or author aliases or affiliations or notable works

# code for the cleaning produced by Gemini with the following prompt:
# the author column may continue multiple authors, or authors + translators or editors or illustrators or collaborators or compilers, or author aliases or affiliations or notable works please produce the parsing python code that accepts a single author string, and outputs: (a) an author list (b) an author support dict in the form {"role": role_string, "name": name_string} for example: author = "a and b" would result in (a) ["a", "b"] and (b) {} example 2: author = "a translated by b" would result in (a) ["a"] (b) {"translator":"b"} the following details contains the conjoining words present in the column along with examples and frequency Based on an analysis of the **`author`** column in the dataset, here are all the conjoining stop words, conjunctions, and connecting phrases used to link co-authors, contributors, editors, translators, illustrators, or pseudonyms:-----### **Assumptions Made** - **Conjoining terms & connecting phrases** include conjunctions, prepositions, ampersands, and attribution phrases (such as *"edited by"*, *"translated by"*, *"writing as"*, etc.) connecting multiple individuals or defining contributor roles. - **Name particles** forming standard parts of single surnames (e.g., *"de"*, *"la"*, *"van"*, *"von"*, *"du"*) were excluded as they are part of individual proper names rather than conjunctions/connectors.-----### **Complete List of Conjoining Words & Phrases**#### **1. Primary Conjunctions & Symbols** * **`and`** * **Occurrences**: 1,158 records (817 unique author combinations) * **Top Examples**: * *"Agnes Rogers and Frederick Lewis Allen"* * *"Mrs. Phillip Boyer and Mrs. Cheever Cowdin"* * *"Benjamin Stolberg and Warren Vinton"* * *"Stewart Alsop and Thomas Braden"* * *"Virginia and Leonard Woolf"* * **`with`** * **Occurrences**: 659 records (610 unique author combinations) * **Top Examples**: * *"Dr. Neil Solomon with Sally Sheppard"* * *"Leo Durocher with Ed Linn"* * *"Arnold Schwarzenegger with Douglas Kent Hall"* * *"Craig Claiborne with Pierre Franey"* * *"Harry Markopolos with others"* * **`&`** (Ampersand) * **Occurrences**: 5 records (5 unique author combinations) * **Supporting Records**: * *"Milton & Rose Friedman"* * *"Willie & Korie Robertson with Mark Schlabach"* * *"Frank Calabrese Jr. with Kieth & Kent Zimmerman and Paul Pompian"*-----#### **2. Contribution & Role Connectors** * **`edited by`** * **Occurrences**: 19 records (19 unique author combinations) * **Top Examples**: * *"Hannah Crafts. Edited by Henry Louis Gates Jr"* * *"J. R. R. Tolkien. Edited by Christopher Tolkien"* * *"William F. Buckley Jr. Edited by James Rosen"* * *"Antonin Scalia. Edited by Christopher J. Scalia and Edward Whelan"* * *"Anne Frank. Edited by Otto H. Frank and Mirjam Pressler"* * **`illustrated by`** * **Occurrences**: 12 records (12 unique author combinations) * **Top Examples**: * *"Tom Hegg. Illustrated by Warren Hanson"* * *"Alex Walsh. Illustrated by Jesse Clay"* * *"Khaled Hosseini. Illustrated by Dan Williams"* * *"Sy Montgomery. Illustrated by Rebecca Green"* * *"Will Buxton. Illustrated by Davi Augusto"* * **`the editors of`** * **Occurrences**: 10 records (9 unique author combinations) * **Top Examples**: * *"the editors of Yank"* * *"the editors of Rolling Stone"* * *"the editors of Life magazine"* * **`as told to`** * **Occurrences**: 8 records (8 unique author combinations) * **Top Examples**: * *"Henry Fonda as told to Howard Teichmann"* * *"Grace Jones as told to Paul Morley"* * *"Action Bronson as told to Rachel Wharton"* * **`photographs by`** * **Occurrences**: 3 records (3 unique author combinations) * **Supporting Records**: * *"Carol Saline. Photographs by Sharon J. Wohlmuth"* * *"Ed W. Marsh. Photographs by Douglas Kirkland"* * *"Frances Mayes with Edward Mayes. Photographs by Bob Krist"* * **`writing as`** * **Occurrences**: 2 records (2 unique author combinations) * **Supporting Records**: * *"Michael Crichton writing as Jeffery Hudson"* * *"Richard Price writing as Harry Brandt"* * **`translated by`** * **Occurrences**: 1 record * **Supporting Record**: *"Norman Ohler. Translated by Shaun Whiteside"* * **`compiled by`** * **Occurrences**: 1 record * **Supporting Record**: *"Mother Teresa. Compiled by Lucinda Vardey"* * **`completed by`** * **Occurrences**: 1 record * **Supporting Record**: *"Mario Puzo. Completed by Carol Gino"* * **`by`** (Standalone attribution prefix) * **Occurrences**: 37 records across various attribution patterns * **Top Examples**: * *"by Michael Moore"* * *"Tom Hegg. Illustrated by Warren Hanson"* * *"Alex Walsh. Illustrated by Jesse Clay"* * **`editor`** * **Occurrences**: 1 record * **Supporting Record**: *"Arthur B. Tourtellot, editor"*-----#### **3. Collective & Group Attributions** * **`et al.` / `et al`** * **Occurrences**: 5 records (5 unique author combinations) * **Supporting Records**: * *"Janelle Monáe et al"* * *"Stephen Colbert et al."* * *"David Bender, Chuck D, Thom Hartmann et al"* * *"Stephen Colbert, Richard Dahm, Paul Dinello, Barry Julien, Tom Purcell et al."* * **`and others`** * **Occurrences**: 3 records (3 unique author combinations) * **Supporting Records**: * *"Kay Robertson and others with Beth Clark"* * *"Chelsea Handler, Glen Handler, Roy Handler and others"* * **`with the collaboration of`** * **Occurrences**: 1 record * **Supporting Record**: *"John Richardson with the collaboration of Marilyn McCully"* * **`the creators of`** * **Occurrences**: 1 record * **Supporting Record**: *"W. R. Bolen and the creators of TotalFratMove.com"* * **`members of`** * **Occurrences**: 1 record * **Supporting Record**: *"Mitchell Zuckoff with members of the Annex Security Team"* * **`with others`** * **Occurrences**: 1 record * **Supporting Record**: *"Harry Markopolos with others"* * **`aka`** * **Occurrences**: 1 record * **Supporting Record**: *"Anonymous aka Gladys Huntington"*


import re

def parse_author_string(author_str):
    """
    Parses an author string into a list of primary authors and a dictionary of support roles.

    Args:
        author_str (str): The raw author string from the dataset.

    Returns:
        tuple: (author_list, support_dict)
            - author_list (list of str): Primary authors.
            - support_dict (dict): Support roles and their corresponding names.
    """
    if not isinstance(author_str, str) or not author_str.strip():
        return [], {}

    support_dict = {}
    main_str = author_str.strip()

    # 1. Clean up standalone attribution prefix
    if main_str.lower().startswith('by '):
        main_str = main_str[3:].strip()

    # 2. Special case for trailing ", editor"
    if main_str.lower().endswith(', editor'):
        support_dict['editor'] = main_str[:-8].strip()
        return [], support_dict

    # 3. Define support role patterns
    # The order matters! We want to catch longer phrases before shorter ones (e.g., "with the collaboration of" before "with").
    role_patterns = [
        (r'(?i)(?:\.\s*)?translated by\s+(.+)', 'translator'),
        (r'(?i)(?:\.\s*)?edited by\s+(.+)', 'editor'),
        (r'(?i)(?:\.\s*)?illustrated by\s+(.+)', 'illustrator'),
        (r'(?i)(?:\.\s*)?photographs by\s+(.+)', 'photographer'),
        (r'(?i)(?:\.\s*)?compiled by\s+(.+)', 'compiler'),
        (r'(?i)(?:\.\s*)?completed by\s+(.+)', 'completer'),
        (r'(?i)(?:\.\s*)?as told to\s+(.+)', 'as told to'),
        (r'(?i)(?:\.\s*)?(?:writing as|aka)\s+(.+)', 'pseudonym'),
        (r'(?i)(?:\.\s*)?with the collaboration of\s+(.+)', 'collaborator'),
        (r'(?i)(?:\.\s*)?with\s+(.+)', 'collaborator')
    ]

    # Extract support roles
    for pattern, role in role_patterns:
        match = re.search(pattern, main_str)
        if match:
            names = match.group(1).strip()
            # Clean up trailing periods
            if names.endswith('.'):
                names = names[:-1].strip()

            support_dict[role] = names
            # Truncate the main string to remove the matched role and everything after it
            main_str = main_str[:match.start()].strip()

    # 4. Handle Collective & Group Attributions at the end of the remaining string
    et_al_match = re.search(r'(?i)\s*,?\s*(et al\.?|and others|with others)$', main_str)
    if et_al_match:
        support_dict['others'] = et_al_match.group(1).strip().lower()
        main_str = main_str[:et_al_match.start()].strip()

    # 5. Parse primary authors
    author_list = []
    if main_str:
        # Split by " and " or " & "
        parts = re.split(r'(?i)\s+and\s+|\s+&\s+', main_str)

        for part in parts:
            # Further split by commas (for lists like "Author A, Author B and Author C")
            sub_parts = [p.strip() for p in part.split(',')]
            for sp in sub_parts:
                if sp:
                    author_list.append(sp)

    return author_list, support_dict

# ==========================================
# Example Tests based on your provided data
# ==========================================
if __name__ == "__main__":
    test_cases = [
        # "a and b",
        # "a translated by b",
        # "Hannah Crafts. Edited by Henry Louis Gates Jr",
        # "Agnes Rogers and Frederick Lewis Allen",
        # "Craig Claiborne with Pierre Franey",
        # "Tom Hegg. Illustrated by Warren Hanson",
        # "Henry Fonda as told to Howard Teichmann",
        # "Michael Crichton writing as Jeffery Hudson",
        # "Stephen Colbert, Richard Dahm, Paul Dinello, Barry Julien, Tom Purcell et al.",
        # "Arthur B. Tourtellot, editor",
        # "by Michael Moore",
        # "the editors of Yank",

        "John Richardson with the collaboration of Marilyn McCully",
        "Kay Robertson and others with Beth Clark",
        "Chelsea Handler, Glen Handler, Roy Handler and others",
        "W. R. Bolen and the creators of TotalFratMove.com",
        "Anonymous aka Gladys Huntington",
        "Stephen Colbert, Richard Dahm, Paul Dinello, Barry Julien, Tom Purcell et al.",
        "Mario Puzo. Completed by Carol Gino",
        "Michael Crichton writing as Jeffery Hudson",
        "Frances Mayes with Edward Mayes. Photographs by Bob Krist",
        "Milton & Rose Friedman",
    ]

    for test in test_cases:
        authors, support = parse_author_string(test)
        print(f"Original: '{test}'")
        print(f"  (a) Authors : {authors}")
        print(f"  (b) Support : {support}\n")


