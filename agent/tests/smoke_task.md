This is a connection test of the program that runs you. It is not real work: the "scene" is a stand-in and the tools
below return made-up values. Do exactly these steps in this order, one tool call per step, and nothing else:

1. In Bash: `{python} {lptk}/client6.py {work} views`
2. Open the picture that reply names (it is in {work}) with the Read tool.
3. With the Write tool, write the file {work}/note.txt: one line that says what colour the picture is.
4. In Bash: `{python} {lptk}/client6.py {work} save '["final"]'`
5. In Bash: `{python} {lptk}/client6.py {work} export '["{work}/final.blend"]'`

Then write your final message: one line per step saying what happened. (You started at {start}.)
