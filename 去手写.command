#!/bin/zsh
cd "${0:A:h}" || exit 1
input=$(osascript -e 'POSIX path of (choose file with prompt "选择要去手写的试卷图片" of type {"public.jpeg","public.png"})') || exit 0
output="${input:r}_去手写.png"
i=1
while [[ -e "$output" ]]; do
  output="${input:r}_去手写_$i.png"
  (( i++ ))
done
.venv/bin/python erase.py --input "$input" --output "$output" && open "$output"
