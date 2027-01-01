"""Line check tests (no Mealie): python -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from linecheck import check, leading_quantity, leading_unit, numbers  # noqa: E402


def wrong(line, q, u, f, n=None, s=()):
    return check(line, q, u, f, n, list(s))[0]


def review(line, q, u, f, n=None, s=()):
    return check(line, q, u, f, n, list(s))[1]


class Lines(unittest.TestCase):
    def test_quantities(self):
        for line, want in (("⅔ cup water", 2 / 3), ("1 ¼ tsp salt", 1.25), ("1 ¹/₂ cups rice", 1.5), ("2 1/3 cups flour", 7 / 3),
                           ("2-3 cloves garlic", 2), ("half a lime", 0.5), ("a bag of apples", 1), ("93% lean beef", 0),
                           ("salt", None), ("110g/4oz sugar", 110)):
            with self.subTest(line=line):
                got = leading_quantity(line)
                self.assertTrue(got is None if want is None else abs(got - want) < 1e-9, got)

    def test_units(self):
        for line, want in (("2 T port", "tablespoon"), ("1 (14-ounce) package tofu", "pack"), ("1 to 2 tsp miso", "teaspoon"),
                           ("2 large eggs", None), ("3 tins tomatoes", "can"), ("0.5 c sugar", "cup"), ("salt", None),
                           ("2 15 ounce cans diced tomatoes", "can"), ("1 28-ounce can tomatoes", "can")):
            with self.subTest(line=line):
                self.assertEqual(leading_unit(line), want)

    def test_right_lines_are_clean(self):
        for args in (("⅔ cup panko bread crumbs", 0.667, "cup", "panko bread crumb"),
                     ("2 tablespoons tamari or soy sauce", 2, "tablespoon", "tamari", None, ["soy sauce"]),
                     ("Pinch of salt", 1, "pinch", "salt"), ("Optional: pinch of pepper", 1, "pinch", "pepper", "optional"),
                     ("Salt and pepper, to taste", 0, None, "salt", "and pepper, to taste"),
                     ("5 fresh basil leaves (chopped)", 5, None, "basil leaf", "fresh, chopped"),
                     ("1 (28 oz) can whole peeled tomatoes", 1, "can", "whole peeled tomato", "28 oz"),
                     ("2 sub rolls, split", 2, None, "sub roll", "split"), ("Zest of 1 lemon", 1, None, "lemon", "zest")):
            with self.subTest(line=args[0]):
                self.assertEqual(check(args[0], args[1], args[2], args[3], args[4] if len(args) > 4 else None,
                                       args[5] if len(args) > 5 else []), ([], []))

    def test_wrong_lines(self):
        self.assertTrue(wrong("⅔ cup panko", 0.75, "cup", "panko"))
        self.assertTrue(wrong("2 teaspoons maple syrup (optional)", 2, "tablespoon", "maple syrup", "optional"))
        self.assertTrue(wrong("Nonstick cooking spray", 1, None, "nonstick cooking spray"))
        self.assertTrue(wrong("3 large eggs", 3, "large", "egg"))
        self.assertTrue(wrong("2 sub rolls", 2, "roll", "sub roll"))
        self.assertTrue(wrong("Pinch of salt", 0, "pinch", "salt"))
        self.assertTrue(wrong("1 cup", 1, "cup", None))
        self.assertTrue(wrong("93% lean beef", 93, None, "lean beef"))

    def test_lost_and_added_words(self):
        self.assertIn("grated", review("½ cup shaved or grated parmesan", 0.5, "cup", "parmesan", "shaved")[0])
        self.assertIn("medium", review("6 scallions, sliced", 6, None, "scallion", "medium, sliced")[0])
        self.assertIn("0.25", review("1 sprig basil or 1/4 tsp oregano", 1, "sprig", "basil", "or tsp", ["oregano"])[0])
        self.assertEqual(numbers("1½-inch and 2 1/4"), [1.5, 2.25])


if __name__ == "__main__":
    unittest.main()
