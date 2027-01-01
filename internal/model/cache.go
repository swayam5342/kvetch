package model

// KVCache stores the keys and values of every past position, so that Step
// does not compute them again.
//
// The layout is [layer][kvHead][pos][headDim], so that attention, which reads
// one head over all positions, walks straight through memory.
type KVCache struct {
	kvHeads, headDim, maxSeq int
	k, v                     []float32
}

func (c *KVCache) at(layer, pos, kvHead int) int {
	return ((layer*c.kvHeads+kvHead)*c.maxSeq + pos) * c.headDim
}

// NewKVCache allocates room for maxSeq positions.
func NewKVCache(c Config, maxSeq int) *KVCache {
	n := c.Layers * maxSeq * c.KVHeads * c.HeadDim
	return &KVCache{c.KVHeads, c.HeadDim, maxSeq, make([]float32, n), make([]float32, n)}
}

// Put stores the keys (after RoPE) and values of one position. k and v each
// hold KVHeads*HeadDim values, and are copied.
func (c *KVCache) Put(layer, pos int, k, v []float32) {
	for h := range c.kvHeads {
		from := h * c.headDim
		copy(c.Key(layer, pos, h), k[from:])
		copy(c.Value(layer, pos, h), v[from:])
	}
}

// Key returns one key head, HeadDim values, without copying.
func (c *KVCache) Key(layer, pos, kvHead int) []float32 {
	i := c.at(layer, pos, kvHead)
	return c.k[i : i+c.headDim]
}

// Value returns one value head, HeadDim values, without copying.
func (c *KVCache) Value(layer, pos, kvHead int) []float32 {
	i := c.at(layer, pos, kvHead)
	return c.v[i : i+c.headDim]
}
