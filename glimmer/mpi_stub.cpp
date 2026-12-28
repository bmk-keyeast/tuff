// tt-metal's libraries reference two fault-tolerance calls that only its own Open MPI build has. One card never makes
// them; without that build installed these definitions let the program link against the distribution's Open MPI.
extern "C" {
int MPIX_Comm_revoke(void*) { return -1; }
int MPIX_Comm_shrink(void*, void*) { return -1; }
}
