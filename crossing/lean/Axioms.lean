import Crossing
open Crossing
#check @never_off_the_kerb_on_red
#print axioms never_off_the_kerb_on_red
#print axioms never_off_the_kerb_on_red_A
#print axioms never_off_the_kerb_on_red_B
#print axioms never_off_the_kerb_on_red_C
#print axioms never_off_the_kerb_on_red_D
#print axioms game_is_over
#print axioms executor_finishes
#print axioms actual_finishes
#print axioms it_does_cross
#print axioms permit_steps_off_on_red
#print axioms release4_steps_off_on_red
#eval (reached crossingE).length
#eval (game crossingE { t0 := 0, cap := 300, release := 4, hits := noCars, wx := fun _ => 72 }).enters
