from repopilot.classifier.data import CLASSES
from repopilot.classifier.lora import LABEL_TO_ID, LoraConfig, batches


def test_batches_covers_every_item_once_in_order() -> None:
    assert list(batches(list(range(7)), 3)) == [[0, 1, 2], [3, 4, 5], [6]]
    assert list(batches([], 3)) == []


def test_label_ids_round_trip_through_classes() -> None:
    assert [CLASSES[LABEL_TO_ID[label]] for label in CLASSES] == list(CLASSES)


def test_default_config_is_small_enough_for_a_laptop() -> None:
    config = LoraConfig()

    assert config.base_model == "distilroberta-base"
    assert config.rank <= 16 and config.max_length <= 512
