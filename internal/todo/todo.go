// Package todo marks the parts of kvetch that are left for you to write.
//
// Delete each todo.Stub call as you implement the function around it. Tests
// for unwritten functions are skipped, so `go test ./...` stays green and the
// skip messages show what is left.
package todo

import "fmt"

// Unimplemented is the panic value raised by Stub.
type Unimplemented struct{ Milestone, What string }

func (u Unimplemented) Error() string {
	return fmt.Sprintf("not implemented yet: %s (milestone %s, see DESIGN.md)", u.What, u.Milestone)
}

// Stub panics with an Unimplemented value.
func Stub(milestone, what string) { panic(Unimplemented{milestone, what}) }

// Skipper is the part of *testing.T that Skip needs.
type Skipper interface {
	Helper()
	Skip(args ...any)
}

// Skip, when deferred in a test, turns a Stub panic into a skipped test.
// Every other panic is passed on.
func Skip(t Skipper) {
	t.Helper()
	switch r := recover().(type) {
	case nil:
	case Unimplemented:
		t.Skip(r.Error())
	default:
		panic(r)
	}
}

// Catch, when deferred, turns a Stub panic into an error.
func Catch(err *error) {
	switch r := recover().(type) {
	case nil:
	case Unimplemented:
		*err = r
	default:
		panic(r)
	}
}
