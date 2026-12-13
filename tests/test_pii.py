from trusted_rag.pii import mask_pii


def test_masks_every_email_not_just_the_first():
    r = mask_pii("Écrivez à a.b@exemple.fr ou c.d@exemple.com")
    assert r.text == "Écrivez à [EMAIL] ou [EMAIL]"
    assert r.findings == {"EMAIL": 2}


def test_valid_iban_is_masked_invalid_is_kept():
    assert "[IBAN]" in mask_pii("IBAN FR14 2004 1010 0505 0001 3M02 606").text
    assert "[IBAN]" not in mask_pii("Référence FR14 2004 1010 0505 0001 3M02 607").text


def test_card_number_needs_valid_luhn():
    assert "[CARD]" in mask_pii("carte 4111 1111 1111 1111").text
    assert "[CARD]" not in mask_pii("dossier 1234 5678 9012 3456").text


def test_french_social_security_number_with_valid_key():
    # Key = 97 - (1850578006084 mod 97) = 91
    assert "[NIR]" in mask_pii("NIR 1 85 05 78 006 084 91").text
    assert "[NIR]" not in mask_pii("NIR 1 85 05 78 006 084 92").text


def test_phone_and_plate():
    r = mask_pii("Appelez le 06 12 34 56 78 ou +33 6 12 34 56 78, véhicule AB-123-CD")
    assert r.findings == {"PHONE": 2, "PLATE": 1}
    assert "06 12" not in r.text and "AB-123-CD" not in r.text


def test_amounts_and_dates_are_not_flagged():
    text = "Franchise de 150 € depuis le 01/03/2025, plafond 15 000 €"
    assert mask_pii(text).text == text
