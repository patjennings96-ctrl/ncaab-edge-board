# Torvik (T-Rank) paste — on trial

1. In Chrome, open **barttorvik.com/2027_team_results.csv** (it shows as plain
   text). Press Ctrl+A (Cmd+A on a Mac), then Ctrl+C.
   (Copying the whole ratings table on barttorvik.com/trank.php works too.)
2. On GitHub, open `data/external/torvik/paste.txt`, click the pencil (edit),
   select all, paste, and click **Commit changes**. (First time: use
   **Add file → Create new file** and name it `data/external/torvik/paste.txt`.)

The commit starts a refresh. The model converts the paste to `teams.csv` and
stamps the date. A paste older than 3 days is ignored.

Torvik is **not** blended into the plays. Each game logs what Torvik alone
says, and the model only starts using it (as a correction where Torvik and
KenPom disagree) once a day-by-day test on at least 200 finished games shows a
clear improvement: the margin error drops by 0.05 points or more, and by more
than luck would explain. Cal's model doesn't use it.
