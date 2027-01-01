---
"@plaguefps/img": patch
---

Write JPEG about twice as fast and GIF up to 1.8 times as fast, and read PNG with less copying. The files stay the same, except that JPEG files written on CPUs without AVX2, such as ARM, are now those that other CPUs write.
