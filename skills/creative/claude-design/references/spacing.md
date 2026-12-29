# Check spacing in a rendered layout

When two edges should meet, a screenshot can hide an overlap. Check the rendered boxes after the interaction settles. For example, in `browser_exec`, replace these selectors with the two visible elements in left-to-right order.

```python
print(js("""(() => {
  const a = document.querySelector('#left').getBoundingClientRect();
  const b = document.querySelector('#right').getBoundingClientRect();
  return {
    gap: b.left - a.right,
    sharedHeight: Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top)
  };
})()"""))
```

For axis-aligned boxes with positive shared height, a negative gap means overlap. Compare the signed gap in CSS pixels with the requested spacing at each affected width. For a vertical stack, swap axes. Keep the screenshot check for clipping and visual details the boxes cannot show.

For example, if the first box ends at 185.5 and the next starts at 182, the boxes overlap by 3.5 CSS pixels when their vertical spans intersect. Compare the measured spacing to the brief, including any stated tolerance. After a repair, repeat the check in the same state. If either selector is missing or the element is hidden, report that the check could not be verified.
