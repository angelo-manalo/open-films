"""What is written over the picture: a few words of what is said, for whoever watches without the sound."""
from stage_core import props
from stage_core.acts import Said, ramp


class Captions:
    """A stage with some. `SAYS`: {a row of its sheet: (when it comes, when it goes)}; `OF` how many rows there are."""
    SAYS, OF, FOOT = {}, 1, .775

    def said(self, t):
        for row, (a, b) in self.SAYS.items():
            if a <= t < b:
                return Said("said", row, self.OF, props.ROW, (.5, self.FOOT), dark=.34, up=min(ramp(t, (a, .25), (a + .07, 1)), ramp(t, (b - .14, 1), (b, 0))))
