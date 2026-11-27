from fashion_search.text import tokenize, words


def test_possessives_plurals_and_case_collapse_to_one_form():
    assert tokenize("Women's Rain Jackets") == tokenize("womens rain jacket") == ["women", "rain", "jacket"]


def test_spelling_variants_of_t_shirt_match():
    assert tokenize("T-Shirt") == tokenize("t shirts") == tokenize("tshirt")


def test_stopwords_and_conversational_filler_are_dropped():
    assert words("I need something to wear to the beach") == ["wear", "beach"]


def test_numbers_survive_for_sizes_and_pack_counts():
    assert "3" in tokenize("3 Pack Socks")
