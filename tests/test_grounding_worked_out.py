from sar_financial_graphrag.agents.loop import decision_is_grounded, unsupported_figures

EV = ["Revenue was $955,481 for the quarter, compared to $664,240. Product sales, net 317.4 273.0. Fees 6,858,000 and 4,549,000. "
      "Sales rose from $1.58 billion to $1.65 billion.", "PAB outcome=yes"]


def test_a_change_worked_out_in_the_notes_from_shown_figures_is_supported():
    for note, reason in [
        ("revenue was $955,481, up from $664,240 in the same quarter of 2025, a 43.8% increase", "growth of 43.8%"),
        ("product sales increased by $44.4 million (from $273.0 to $317.4)", "sales rose by $44.4 million"),
        ("fees were $6,858,000 vs $4,549,000, a change of $2,309,000", "fees rose by $2,309,000"),
        ("sales increased from $1.58 billion to $1.65 billion, a 4.4% increase", "a 4.4% increase"),
    ]:
        assert unsupported_figures(reason, EV) and not unsupported_figures(reason, EV, [note]), note
    assert unsupported_figures("a decrease over the 9 months ended September 30, 2025", EV) == []
    assert decision_is_grounded("AAA grew 43.8%, like PAB, which resolved yes", EV, ["PAB"], "AAA",
                                ["revenue was $955,481, up from $664,240, a 43.8% increase"])


def test_a_note_cannot_launder_a_figure():
    for note, reason in [
        ("revenue was $955,481, up from $664,240, a 48.3% increase", "growth of 48.3%"),              # wrong arithmetic
        ("revenue was $900,000, up from $600,000, a 50% increase", "growth of 50%"),                   # figures never shown
        ("revenue grew 43.7%", "growth of 43.7%"),                                                    # nothing to check it with
        ("revenue was $955,481, up from $664,240", "growth of 12.5%"),
    ]:
        assert unsupported_figures(reason, EV, [note]), note
